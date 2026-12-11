//go:build darwin || linux

package main

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"
)

const (
	initialTestAuth   = `{"tokens":{"id_token":"id","access_token":"access","refresh_token":"initial"}}`
	refreshedTestAuth = `{"tokens":{"id_token":"id","access_token":"access","refresh_token":"refreshed"}}`
	priorTestOutbox   = "previous outbox bytes\n"
	codexStubTestFlag = "-test.run=^TestCodexShutdownStub$"
)

func TestPublishCredentialValidatesAuth(t *testing.T) {
	for _, testCase := range []struct {
		name string
		raw  string
		want string
	}{
		{"empty", "", "JSON"},
		{"truncated", `{"tokens":{"id_token":"do-not-echo"`, "JSON"},
		{"invalid UTF-8", `{"tokens":{"id_token":"id","access_token":"access","refresh_token":"` + "\xff" + `"}}`, "JSON"},
		{"missing tokens", `{"other":"do-not-echo"}`, "tokens"},
		{"tokens array", `{"tokens":["do-not-echo"]}`, "tokens"},
		{"missing id token", `{"tokens":{"access_token":"do-not-echo","refresh_token":"refresh"}}`, "id_token"},
		{"null access token", `{"tokens":{"id_token":"do-not-echo","access_token":null,"refresh_token":"refresh"}}`, "access_token"},
		{"empty refresh token", `{"tokens":{"id_token":"do-not-echo","access_token":"access","refresh_token":""}}`, "refresh_token"},
		{"numeric refresh token", `{"tokens":{"id_token":"do-not-echo","access_token":"access","refresh_token":3}}`, "refresh_token"},
		{"wrong key casing", `{"tokens":{"id_token":"do-not-echo","access_token":"access","Refresh_Token":"value"}}`, "refresh_token"},
		{"valid", " \n" + refreshedTestAuth + "\n", ""},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			auth, outbox, owner := codexTestCredentialPaths(t, testCase.raw)
			err := publishCredential(auth, outbox, owner)
			if testCase.want == "" {
				if err != nil {
					t.Fatal(err)
				}
				assertTestOutbox(t, outbox, testCase.raw)
				return
			}
			if err == nil || !strings.Contains(err.Error(), testCase.want) {
				t.Fatalf("publish error = %v, want %q", err, testCase.want)
			}
			if strings.Contains(err.Error(), "do-not-echo") {
				t.Fatal("validation diagnostic exposed credential contents")
			}
			assertTestOutbox(t, outbox, priorTestOutbox)
		})
	}
}

func TestCodexGenerationSignalBeforeStart(t *testing.T) {
	auth, outbox, _ := codexTestCredentialPaths(t, initialTestAuth)
	scratch := codexTestScratchDirectory(t)
	command := exec.Command(filepath.Join(filepath.Dir(auth), "never-start"))
	command.Env = []string{}
	signals := make(chan os.Signal, 1)
	signals <- syscall.SIGTERM

	err := superviseCodexGeneration(command, trustedCodexCLI{}, signals, time.Second, auth, outbox)
	if status := supervisorExitStatus(err); status != 3 || command.Process != nil {
		t.Fatalf("pre-start interruption = %v (status %d, process %v)", err, status, command.Process)
	}
	assertTestOutbox(t, outbox, initialTestAuth)
	assertTestScratchRemoved(t, scratch)
}

func TestCodexGenerationSignalShutdown(t *testing.T) {
	executable, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	stubDir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	codex := filepath.Join(stubDir, "codex")
	// Reuse the compiled test's stub code at a separate executable path.
	binary, err := os.ReadFile(executable)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(codex, binary, 0o700); err != nil {
		t.Fatal(err)
	}
	for _, testCase := range []struct {
		name   string
		signal syscall.Signal
		mode   string
		grace  time.Duration
		status int
		outbox string
	}{
		{"term interrupts Codex", syscall.SIGTERM, "interrupt", 5 * time.Second, 3, refreshedTestAuth},
		{"int during generation", syscall.SIGINT, "long", 5 * time.Second, 3, refreshedTestAuth},
		{"hup during generation", syscall.SIGHUP, "long", 5 * time.Second, 3, refreshedTestAuth},
		{"term escalates Codex", syscall.SIGTERM, "ignore", 1400 * time.Millisecond, 4, initialTestAuth},
		{"invalid refreshed auth", syscall.SIGTERM, "invalid", 5 * time.Second, 2, priorTestOutbox},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			auth, outbox, _ := codexTestCredentialPaths(t, initialTestAuth)
			scratch := codexTestScratchDirectory(t)
			reader, writer, err := os.Pipe()
			if err != nil {
				t.Fatal(err)
			}
			defer reader.Close()
			defer writer.Close()
			if err := reader.SetReadDeadline(time.Now().Add(15 * time.Second)); err != nil {
				t.Fatal(err)
			}
			ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
			defer cancel()
			command := exec.CommandContext(ctx, executable, codexStubTestFlag, "--", "generation", testCase.mode, "", codex)
			command.Env = []string{"GOMAXPROCS=1"}
			command.ExtraFiles = []*os.File{writer}
			command.Stderr = os.Stderr

			signals := make(chan os.Signal, 1)
			signal.Notify(signals, syscall.SIGTERM, syscall.SIGINT, syscall.SIGHUP)
			defer signal.Stop(signals)
			finished := make(chan error, 1)
			go func() {
				finished <- superviseCodexGeneration(command, trustedCodexCLI{Path: codex}, signals, testCase.grace, auth, outbox)
			}()

			readiness := bufio.NewReader(reader)
			if line, err := readiness.ReadString('\n'); err != nil || line != "ready\n" {
				t.Fatalf("generation readiness = %q, %v", line, err)
			}
			_ = writer.Close()
			signalled := time.Now()
			if err := syscall.Kill(os.Getpid(), testCase.signal); err != nil {
				t.Fatal(err)
			}
			var shutdownErr error
			select {
			case shutdownErr = <-finished:
			case <-ctx.Done():
				t.Fatal("supervised generation did not finish")
			}
			shutdownTime := time.Since(signalled)
			// Each helper holds the pipe open while it runs.
			if _, err := readiness.ReadByte(); !errors.Is(err, io.EOF) {
				t.Fatalf("expected generation and Codex to have exited, got %v", err)
			}
			if status := supervisorExitStatus(shutdownErr); status != testCase.status {
				t.Fatalf("shutdown = %v (status %d), want status %d", shutdownErr, status, testCase.status)
			}
			if testCase.mode == "invalid" && !strings.Contains(shutdownErr.Error(), "JSON") {
				t.Fatalf("shutdown = %v, want auth validation error", shutdownErr)
			}
			if testCase.mode == "ignore" && shutdownTime < testCase.grace {
				t.Fatal("Codex was killed before the shutdown grace elapsed")
			}
			if command.ProcessState == nil {
				t.Fatal("supervisor returned without reaping the generation child")
			}
			if status := command.ProcessState.Sys().(syscall.WaitStatus); status.Signal() != syscall.SIGKILL {
				t.Fatalf("generation wait status = %v, want SIGKILL", status)
			}
			assertTestOutbox(t, outbox, testCase.outbox)
			assertTestScratchRemoved(t, scratch)
		})
	}
}

func TestCodexShutdownStub(t *testing.T) {
	if len(os.Args) != 7 || os.Args[2] != "--" {
		return
	}
	role, mode, auth, codexPath := os.Args[3], os.Args[4], os.Args[5], os.Args[6]
	ready := os.NewFile(3, "ready")
	defer ready.Close()
	if role == "generation" {
		home := os.Getenv("CODEX_HOME")
		if home == "" || os.Getenv(trustedCodexBinEnv) != codexPath {
			t.Fatal("generation did not receive the scratch home and pinned executable")
		}
		auth = filepath.Join(home, "auth.json")
	}
	if role == "generation" && (mode == "interrupt" || mode == "ignore") {
		codex := exec.Command(codexPath, codexStubTestFlag, "--", "codex", mode, auth, codexPath)
		codex.Env = []string{"GOMAXPROCS=1"}
		codex.ExtraFiles = []*os.File{ready}
		codex.Stderr = os.Stderr
		if err := codex.Run(); err != nil {
			t.Fatal(err)
		}
		return
	}
	var interrupts chan os.Signal
	switch mode {
	case "long":
		writeTestCodexAuth(t, auth, refreshedTestAuth)
	case "invalid":
		writeTestCodexAuth(t, auth, `{"tokens":`)
	case "interrupt":
		interrupts = make(chan os.Signal, 1)
		signal.Notify(interrupts, syscall.SIGINT)
		defer signal.Stop(interrupts)
	case "ignore":
		signal.Ignore(syscall.SIGINT)
	}
	if _, err := fmt.Fprintln(ready, "ready"); err != nil {
		t.Fatal(err)
	}
	select {
	case <-interrupts:
		// Remain alive through the second scan so a duplicate signal fails.
		select {
		case <-interrupts:
			t.Fatal("Codex stub received SIGINT twice")
		case <-time.After(1200 * time.Millisecond):
			writeTestCodexAuth(t, auth, refreshedTestAuth)
		}
	case <-time.After(12 * time.Second):
		t.Fatal("Codex or generation stub was left running")
	}
}

func codexTestCredentialPaths(t *testing.T, raw string) (string, string, os.FileInfo) {
	t.Helper()
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	auth := filepath.Join(dir, "auth.json")
	outbox := filepath.Join(dir, "outbox.json")
	writeTestCodexAuth(t, auth, raw)
	writeTestCodexAuth(t, outbox, priorTestOutbox)
	owner, err := os.Stat(auth)
	if err != nil {
		t.Fatal(err)
	}
	return auth, outbox, owner
}

func codexTestScratchDirectory(t *testing.T) string {
	t.Helper()
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	t.Setenv("TMPDIR", dir)
	return dir
}

func assertTestScratchRemoved(t *testing.T, path string) {
	t.Helper()
	entries, err := os.ReadDir(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 0 {
		t.Fatal("supervisor left a Codex scratch home")
	}
}

func writeTestCodexAuth(t *testing.T, path, raw string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(raw), 0o600); err != nil {
		t.Fatal(err)
	}
}

func assertTestOutbox(t *testing.T, path, want string) {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(raw, []byte(want)) {
		t.Fatal("outbox bytes did not match the expected credential snapshot")
	}
}
