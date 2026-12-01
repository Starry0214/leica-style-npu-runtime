/*
 * Copyright 2026 Leica-Style NPU Runtime Contributors
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * Isolated child-process NPU/DSP capability & library probe (PIE executable).
 *
 * Why a child process (PIE disguised as libnpuprobe_exec.so in lib/arm64-v8a/) instead of JNI:
 *   1. In-process setenv() (e.g. ADSP_LIBRARY_PATH) pollutes the host app and any child processes.
 *   2. Native SIGSEGV/SIGABRT inside vendor NPU/DSP drivers cannot be caught by Java try/catch;
 *      a child process isolates crashes and guarantees FD/thread cleanup on exit.
 *   3. On targetSdk >= 29, SELinux blocks execve() from app private filesDir/code_cache,
 *      whereas lib/arm64-v8a/ (nativeLibraryDir) is executable when packaged as ZIP_STORED.
 *
 * Usage:
 *   libnpuprobe_exec.so <nativeLibraryDir> <workDir> [targetLib.so] [symbol1,symbol2,...]
 *
 * Exit codes:
 *   0  = probe succeeded (target library loaded & required symbols found, or device-only check passed)
 *   2  = invalid arguments
 *   10 = dlopen failed
 *   11 = one or more requested symbols missing
 */

#include <android/log.h>
#include <dlfcn.h>
#include <errno.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define TAG "NPUPROBE"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)

static void say(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    char line[1200];
    vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);
    LOGI("%s", line);
    printf("%s\n", line);
    fflush(stdout);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}

static void check_device_node(const char *path) {
    struct stat st;
    if (stat(path, &st) == 0) {
        int r = (access(path, R_OK) == 0);
        int w = (access(path, W_OK) == 0);
        say("  dev %-30s EXISTS (r=%d w=%d mode=0%o)", path, r, w, (unsigned)(st.st_mode & 0777));
    } else {
        say("  dev %-30s ABSENT (errno=%d)", path, errno);
    }
}

static void probe_accelerator_nodes(void) {
    say("-- step1: accelerator device nodes --");
    const char *nodes[] = {
        "/dev/fastrpc-cdsp",
        "/dev/fastrpc-adsp",
        "/dev/adsprpc-smd",
        "/dev/adsprpc-smd-secure",
        "/dev/apusys",
        "/dev/apusys_reviser",
        "/dev/mali0",
        "/dev/kgsl-3d0",
        "/dev/dma_heap/system"
    };
    size_t n = sizeof(nodes) / sizeof(nodes[0]);
    for (size_t i = 0; i < n; i++) {
        check_device_node(nodes[i]);
    }
}

static int probe_symbols(void *handle, const char *csv_symbols) {
    if (!csv_symbols || !csv_symbols[0]) {
        return 0;
    }
    char *copy = strdup(csv_symbols);
    if (!copy) {
        return -1;
    }
    int missing = 0;
    char *saveptr = NULL;
    char *tok = strtok_r(copy, ",", &saveptr);
    while (tok) {
        void *sym = dlsym(handle, tok);
        say("  dlsym %-36s %s (%p)", tok, sym ? "FOUND" : "MISSING", sym);
        if (!sym) {
            missing++;
        }
        tok = strtok_r(NULL, ",", &saveptr);
    }
    free(copy);
    return missing;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        say("usage: %s <nativeLibraryDir> <workDir> [targetLib.so] [sym1,sym2,...]", argv[0]);
        return 2;
    }
    const char *libDir = argv[1];
    const char *workDir = argv[2];
    const char *targetLib = (argc >= 4 && argv[3][0] != '\0') ? argv[3] : NULL;
    const char *symList = (argc >= 5 && argv[4][0] != '\0') ? argv[4] : NULL;

    say("==== NPU isolated child-process probe start ====");
    say("pid=%d ppid=%d libDir=%s workDir=%s", (int)getpid(), (int)getppid(), libDir, workDir);

    // Child-only environment setup: never mutates the parent process environment.
    char adsp[1100];
    snprintf(adsp, sizeof(adsp), "%s:%s:/vendor/lib/rfsa/adsp:/system/vendor/lib/rfsa/adsp", workDir, libDir);
    setenv("ADSP_LIBRARY_PATH", adsp, 1);
    say("-- step0: child-only ADSP_LIBRARY_PATH=%s", adsp);

    probe_accelerator_nodes();

    if (!targetLib) {
        say("No target library specified; device-node probe complete.");
        say("==== NPU probe end (rc=0) ====");
        return 0;
    }

    char fullPath[1024];
    if (targetLib[0] == '/') {
        snprintf(fullPath, sizeof(fullPath), "%s", targetLib);
    } else {
        snprintf(fullPath, sizeof(fullPath), "%s/%s", libDir, targetLib);
    }

    say("-- step2: dlopen(%s) --", fullPath);
    double t0 = now_ms();
    void *h = dlopen(fullPath, RTLD_NOW | RTLD_GLOBAL);
    double load_ms = now_ms() - t0;
    if (!h) {
        say("  dlopen FAILED (%.1fms): %s", load_ms, dlerror());
        say("==== NPU probe end (rc=10) ====");
        return 10;
    }
    say("  dlopen OK (%.1fms) handle=%p", load_ms, h);

    int missing = 0;
    if (symList) {
        say("-- step3: dlsym check --");
        missing = probe_symbols(h, symList);
    }

    dlclose(h);
    int rc = (missing == 0) ? 0 : 11;
    say("==== NPU probe end (rc=%d missing_syms=%d) ====", rc, missing);
    return rc;
}
