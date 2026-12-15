//go:build darwin || linux

package main

import (
	"bytes"
	"context"
	"errors"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"testing"
	"time"

	"golang.org/x/sys/unix"
)

const (
	initialTestAuth   = `{"tokens":{"id_token":"id","access_token":"access","refresh_token":"initial"}}`
	refreshedTestAuth = `{"tokens":{"id_token":"id","access_token":"access","refresh_token":"refreshed"}}`
	priorTestOutbox   = `{"tokens":{"id_token":"id","access_token":"access","refresh_token":"previous"}}`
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
		{"duplicate tokens", `{"tokens":{"id_token":"id","access_token":"access","refresh_token":"old"},"tokens":{"id_token":"id","access_token":"access","refresh_token":"do-not-echo"}}`, "duplicate JSON key"},
		{"duplicate token field", `{"tokens":{"id_token":"id","access_token":"access","refresh_token":"old","refresh_\u0074oken":"do-not-echo"}}`, "duplicate JSON key"},
		{"duplicate secret-like key", `{"do-not-echo":1,"do-not-echo":2}`, "duplicate JSON key"},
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

func TestPublishCredentialRefusesUnsafeSource(t *testing.T) {
	for _, kind := range []string{"FIFO", "symlink", "oversized"} {
		t.Run(kind, func(t *testing.T) {
			auth, outbox, owner := codexTestCredentialPaths(t, initialTestAuth)
			source := filepath.Join(filepath.Dir(auth), "unsafe-source")
			var want string
			switch kind {
			case "FIFO":
				want = "regular file"
				if err := unix.Mkfifo(source, 0o600); err != nil {
					t.Fatal(err)
				}
			case "symlink":
				want = "could not open"
				if err := os.Symlink(auth, source); err != nil {
					t.Fatal(err)
				}
			case "oversized":
				want = "no larger than 1 MiB"
				writeTestCodexAuth(t, source, refreshedTestAuth+strings.Repeat(" ", maxCodexAuthBytes+1-len(refreshedTestAuth)))
			}
			if err := publishCredential(source, outbox, owner); err == nil || !strings.Contains(err.Error(), want) {
				t.Fatalf("publish error = %v, want %q", err, want)
			}
			assertTestOutbox(t, outbox, priorTestOutbox)
		})
	}
}

func TestCodexGenerationDoesNotPublishBeforeLaunch(t *testing.T) {
	for _, interrupted := range []bool{false, true} {
		auth, outbox, _ := codexTestCredentialPaths(t, initialTestAuth)
		scratch := codexTestScratchDirectory(t)
		command := exec.Command(filepath.Join(filepath.Dir(auth), "never-start"))
		command.Env = []string{}
		signals := make(chan os.Signal, 1)
		wantStatus := 2
		if interrupted {
			signals <- syscall.SIGTERM
			wantStatus = 3
		}

		err := superviseCodexGeneration(command, trustedCodexCLI{}, signals, time.Second, auth, outbox)
		if status := supervisorExitStatus(err); status != wantStatus || command.Process != nil {
			t.Fatalf("pre-start result = %v (status %d, process %v), want %d", err, status, command.Process, wantStatus)
		}
		assertTestOutbox(t, outbox, priorTestOutbox)
		assertTestScratchRemoved(t, scratch)
	}
}

func TestPublishGenerationCredentialStatus(t *testing.T) {
	generationFailed := errors.New("generation failed")
	interrupted := &codexInterruption{signal: syscall.SIGTERM}
	unverified := &unknownCodexAuth{err: errors.New("escalated")}
	survivor := &unknownCodexAuth{err: errors.New("could not confirm group exit"), publicationUnsafe: true}
	for _, testCase := range []struct {
		name   string
		runErr error
		source string
		status int
		outbox string
	}{
		{"success", nil, refreshedTestAuth, 0, refreshedTestAuth},
		{"ordinary failure", generationFailed, refreshedTestAuth, 2, refreshedTestAuth},
		{"clean interruption", interrupted, refreshedTestAuth, 3, refreshedTestAuth},
		{"escalation", unverified, refreshedTestAuth, 4, refreshedTestAuth},
		{"stale group", survivor, refreshedTestAuth, 4, priorTestOutbox},
		{"validation after success", nil, "{", 4, priorTestOutbox},
		{"validation after ordinary failure", generationFailed, "{", 4, priorTestOutbox},
		{"validation after clean interruption", interrupted, "{", 4, priorTestOutbox},
		{"validation after escalation", unverified, "{", 4, priorTestOutbox},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			auth, outbox, owner := codexTestCredentialPaths(t, testCase.source)
			err := publishGenerationCredential(true, testCase.runErr, func() error {
				return publishCredential(auth, outbox, owner)
			})
			if status := supervisorExitStatus(err); status != testCase.status {
				t.Fatalf("generation result = %v (status %d), want %d", err, status, testCase.status)
			}
			if !errors.Is(err, testCase.runErr) && testCase.runErr != nil {
				t.Fatalf("generation result lost original error: %v", err)
			}
			assertTestOutbox(t, outbox, testCase.outbox)
		})
	}
	for _, runErr := range []error{nil, generationFailed, interrupted, unverified} {
		auth, outbox, owner := codexTestCredentialPaths(t, refreshedTestAuth)
		err := publishGenerationCredential(true, runErr, func() error {
			return publishCredential(auth, filepath.Join(outbox, "nonexistent"), owner)
		})
		if status := supervisorExitStatus(err); status != 4 || !strings.Contains(err.Error(), "outbox") {
			t.Fatalf("publication failure after %v = %v (status %d)", runErr, err, status)
		}
		assertTestOutbox(t, outbox, priorTestOutbox)
	}
}

func TestInterruptibleBrokerInitialization(t *testing.T) {
	signals := make(chan os.Signal, 1)
	unblocked := make(chan struct{})
	readWoken := false
	err := interruptibleBrokerInitialization(signals, func() {
		close(unblocked)
	}, func() error {
		signals <- syscall.SIGHUP
		select {
		case <-unblocked:
			readWoken = true
			return errors.New("broker socket shutdown")
		case <-time.After(time.Second):
			return errors.New("broker initialization remained blocked")
		}
	})
	var interrupted *codexInterruption
	if status := supervisorExitStatus(err); status != 3 || !errors.As(err, &interrupted) || interrupted.signal != syscall.SIGHUP {
		t.Fatalf("interrupted broker initialization = %v (status %d)", err, status)
	}
	if !readWoken {
		t.Fatal("startup interruption did not unblock broker I/O before the deadline")
	}
}

const (
	shutdownStubFlag = "-test.run=^TestOwnedCodexShutdownStub$"
	shutdownStubEnv  = "AXIOM_ENCODE_SHUTDOWN_TEST_STUB=1"
)

func TestOwnedCodexGenerationShutdown(t *testing.T) {
	executable, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	pinned := filepath.Join(dir, "pinned-stub")
	// The compiled test contains all the synthetic roles. A separate copy
	// gives only the pinned role the executable path that triggers SIGINT.
	source, err := os.Open(executable)
	if err != nil {
		t.Fatal(err)
	}
	defer source.Close()
	copyFile, err := os.OpenFile(pinned, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0o700)
	if err != nil {
		t.Fatal(err)
	}
	_, copyErr := io.Copy(copyFile, source)
	if err := errors.Join(copyErr, copyFile.Close()); err != nil {
		t.Fatal(err)
	}

	for _, testCase := range []struct {
		name       string
		mode       string
		sig        syscall.Signal
		wantStatus int
		wantOutbox string
		wantErr    string
	}{
		{"SIGTERM to pinned grandchild", "interrupt", syscall.SIGTERM, 3, refreshedTestAuth, ""},
		{"SIGINT with ordinary helper", "helper", syscall.SIGINT, 3, refreshedTestAuth, ""},
		{"SIGHUP with ordinary helper", "helper", syscall.SIGHUP, 3, refreshedTestAuth, ""},
		{"pinned grandchild ignores SIGINT", "ignore", syscall.SIGTERM, 4, initialTestAuth, "grace period"},
		{"invalid auth on SIGINT", "invalid", syscall.SIGTERM, 4, priorTestOutbox, "JSON"},
		{"live pinned member after leader exit", "orphan", 0, 0, refreshedTestAuth, ""},
		{"short-lived shell session", "tool", 0, 0, refreshedTestAuth, ""},
		{"new group reparented before first scan", "reparented", 0, 4, priorTestOutbox, "outside the private generation group at final reconciliation"},
		{"pinned grandchild changes group", "setpgid", syscall.SIGTERM, 4, priorTestOutbox, "outside the private generation group"},
		{"pinned grandchild changes session", "setsid", syscall.SIGTERM, 4, priorTestOutbox, "outside the private generation group"},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			wantStatus, wantOutbox, wantErr := testCase.wantStatus, testCase.wantOutbox, testCase.wantErr
			if runtime.GOOS == "darwin" {
				switch testCase.mode {
				case "interrupt", "ignore", "invalid", "orphan":
					wantStatus, wantOutbox, wantErr = 4, priorTestOutbox, "identity-bound Codex SIGINT is unavailable on Darwin"
				}
			}
			auth, outbox, owner := codexTestCredentialPaths(t, initialTestAuth)
			err := runOwnedShutdownFixture(t, executable, pinned, auth, testCase.mode, testCase.sig)
			err = publishGenerationCredential(true, err, func() error {
				return publishCredential(auth, outbox, owner)
			})
			if status := supervisorExitStatus(err); status != wantStatus ||
				(wantErr != "" && (err == nil || !strings.Contains(err.Error(), wantErr))) {
				t.Fatalf("shutdown = %v (status %d), want status %d with %q", err, status, wantStatus, wantErr)
			}
			assertTestOutbox(t, outbox, wantOutbox)
		})
	}
}

// Release the tool only once the monitor has observed it in its own session.
type toolFixtureGroup struct {
	generationGroup
	release *os.File
}

func (group *toolFixtureGroup) listProcesses() ([]processInfo, error) {
	processes, err := group.generationGroup.listProcesses()
	if group.release != nil {
		_ = group.release.Close()
		group.release = nil
		parents := make(map[int]bool)
		for _, process := range processes {
			if process.groupID == group.leader.Pid {
				parents[process.pid] = true
			}
		}
		for _, process := range processes {
			if !process.exited && parents[process.parentPID] && process.sessionID == process.pid {
				return processes, err
			}
		}
		err = errors.Join(err, errors.New("first census missed the live shell session"))
	}
	return processes, err
}

func runOwnedShutdownFixture(t *testing.T, executable, pinned, auth, mode string, sig syscall.Signal) error {
	t.Helper()
	members, memberWriter, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer members.Close()
	defer memberWriter.Close()
	releaseReader, release, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer releaseReader.Close()
	defer release.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	command := exec.CommandContext(ctx, executable, shutdownStubFlag, "--", "leader", mode, auth, pinned)
	command.Env = []string{shutdownStubEnv, "GOMAXPROCS=1"}
	command.ExtraFiles = []*os.File{memberWriter, releaseReader}
	group, err := startGenerationGroup(command, nil)
	if err != nil {
		t.Fatal(err)
	}
	ownsGroup := false
	reaping := false
	defer func() {
		_ = release.Close()
		if !reaping {
			// A test failure may leave a stopped helper. The fixture still
			// owns the session leader here, so the group ID is reserved.
			var err error
			if ownsGroup {
				err = group.signal(syscall.SIGKILL)
			} else {
				err = command.Process.Kill()
			}
			if err != nil && !errors.Is(err, os.ErrProcessDone) {
				t.Errorf("could not clean up the owned fixture group: %v", err)
			}
			_ = waitOwnedStub(command)
		}
	}()
	_ = memberWriter.Close()
	_ = releaseReader.Close()
	leader, err := group.process(group.leader.Pid)
	if err != nil || leader.groupID != group.leader.Pid {
		t.Fatalf("fixture did not start in its own group: %+v, %v", leader, err)
	}
	ownsGroup = true

	dir := filepath.Dir(auth)
	readyBy := time.Now().Add(5 * time.Second)
	waitShutdownStubMarker(t, dir, "ready-leader", readyBy)
	waitShutdownStubMarker(t, dir, "ready-helper", readyBy)
	if mode != "helper" {
		waitShutdownStubMarker(t, dir, "ready-pinned", readyBy)
	}
	var monitored codexGenerationGroup = group
	if mode == "tool" {
		waitShutdownStubMarker(t, dir, "ready-tool", readyBy)
		monitored = &toolFixtureGroup{generationGroup: group, release: release}
	}
	if mode == "orphan" || mode == "reparented" {
		deadline := time.Now().Add(3 * time.Second)
		for {
			exited, err := group.leaderExited()
			if err != nil {
				t.Fatal(err)
			}
			if exited {
				break
			}
			if !waitForCodexPoll(deadline) {
				t.Fatal("fixture leader did not exit to orphan its children")
			}
		}
	}
	signals := make(chan os.Signal, 1)
	if sig != 0 {
		// Exercise the real child signals through the supervisor. Inject the
		// incoming event through its channel, without signalling the runner.
		signals <- sig
	}
	grace := 2 * time.Second
	if mode == "ignore" {
		grace = 300 * time.Millisecond
	}
	shutdownErr := monitorCodexGeneration(monitored, command.Process.Pid, pinned, signals, grace)
	if exited, err := group.leaderExited(); err != nil || !exited {
		t.Fatalf("fixture leader was not exited and waitable after group cleanup: %v, %v", exited, err)
	}
	if err := members.SetReadDeadline(time.Now().Add(2 * time.Second)); err != nil {
		t.Fatal(err)
	}
	var byteRead [1]byte
	if _, err := members.Read(byteRead[:]); !errors.Is(err, io.EOF) {
		t.Fatalf("fixture helper still holds the private group pipe: %v", err)
	}

	// Only the escaped stubs can still be alive. Closing a private pipe
	// lets them exit without signalling a PID or process group.
	if mode == "setsid" || mode == "setpgid" || mode == "reparented" {
		if _, err := os.Stat(filepath.Join(dir, "escaped-stub-released")); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("escaped fixture reported release before its pipe closed: %v", err)
		}
		_ = release.Close()
		waitShutdownStubMarker(t, dir, "escaped-stub-released", time.Now().Add(2*time.Second))
	}
	reaping = true
	waitErr := waitOwnedStub(command)
	if sig == 0 {
		if waitErr != nil {
			t.Fatalf("fixture leader did not exit normally: %v", waitErr)
		}
	} else {
		var exitErr *exec.ExitError
		if !errors.As(waitErr, &exitErr) || exitErr.Sys().(syscall.WaitStatus).Signal() != syscall.SIGKILL {
			t.Fatalf("fixture leader did not exit through private group cleanup: %v", waitErr)
		}
	}
	return shutdownErr
}

func waitOwnedStub(command *exec.Cmd) error {
	done := make(chan error, 1)
	go func() { done <- command.Wait() }()
	select {
	case err := <-done:
		return err
	case <-time.After(2 * time.Second):
		return errors.New("timed out reaping the owned fixture leader")
	}
}

func waitShutdownStubMarker(t *testing.T, dir, marker string, deadline time.Time) {
	t.Helper()
	for {
		_, err := os.Stat(filepath.Join(dir, marker))
		if err == nil {
			return
		}
		if !errors.Is(err, os.ErrNotExist) || !waitForCodexPoll(deadline) {
			t.Fatalf("fixture did not report %s: %v", marker, err)
		}
	}
}

func TestOwnedCodexShutdownStub(t *testing.T) {
	if len(os.Args) != 7 || os.Args[2] != "--" || os.Getenv("AXIOM_ENCODE_SHUTDOWN_TEST_STUB") != "1" {
		return
	}
	role, mode, auth, pinned := os.Args[3], os.Args[4], os.Args[5], os.Args[6]
	dir := filepath.Dir(auth)
	members := os.NewFile(3, "fixture group liveness")
	release := os.NewFile(4, "fixture release")
	defer members.Close()
	defer release.Close()
	escaped := role == "pinned" && (mode == "setsid" || mode == "setpgid" || mode == "reparented")
	if escaped {
		_ = members.Close()
	}
	var child *exec.Cmd
	if role == "leader" {
		helper := exec.Command(os.Args[0], shutdownStubFlag, "--", "helper", mode, auth, pinned)
		helper.Env = []string{shutdownStubEnv, "GOMAXPROCS=1"}
		helper.ExtraFiles = []*os.File{members, release}
		if err := helper.Start(); err != nil {
			t.Fatal(err)
		}
		if mode == "helper" {
			writeTestCodexAuth(t, auth, refreshedTestAuth)
		} else {
			child = exec.Command(pinned, shutdownStubFlag, "--", "pinned", mode, auth, pinned)
			child.SysProcAttr = &syscall.SysProcAttr{Setsid: mode == "setsid", Setpgid: mode == "setpgid" || mode == "reparented"}
		}
	} else if role == "pinned" && mode == "tool" {
		// The sandbox helper can have the same executable path as Codex.
		child = exec.Command(pinned, shutdownStubFlag, "--", "tool", mode, auth, pinned)
		child.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	}
	if child != nil {
		child.Env = []string{shutdownStubEnv, "GOMAXPROCS=1"}
		child.ExtraFiles = []*os.File{members, release}
		if err := child.Start(); err != nil {
			t.Fatal(err)
		}
	}
	var interrupts chan os.Signal
	if role == "pinned" {
		if mode == "ignore" {
			signal.Ignore(syscall.SIGINT)
		} else {
			interrupts = make(chan os.Signal, 1)
			signal.Notify(interrupts, syscall.SIGINT)
			defer signal.Stop(interrupts)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "ready-"+role), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if role == "leader" && (mode == "orphan" || mode == "reparented") {
		return
	}
	if mode == "tool" && child != nil {
		if err := child.Wait(); err != nil {
			t.Fatal(err)
		}
		if role == "pinned" {
			writeTestCodexAuth(t, auth, refreshedTestAuth)
		}
		return
	}
	released := make(chan struct{})
	go func() {
		_, _ = io.Copy(io.Discard, release)
		close(released)
	}()
	select {
	case <-interrupts:
		if escaped {
			t.Fatal("an escaped fixture received SIGINT")
		}
		raw := refreshedTestAuth
		if mode == "invalid" {
			raw = `{"tokens":`
		}
		writeTestCodexAuth(t, auth, raw)
	case <-released:
		if escaped {
			if err := os.WriteFile(filepath.Join(dir, "escaped-stub-released"), nil, 0o600); err != nil {
				t.Fatal(err)
			}
		}
	case <-time.After(12 * time.Second):
		t.Fatal("owned fixture stub exceeded its lifetime")
	}
}

const (
	// These IDs exist only in the fake process table.
	testLeaderPID = 1_000_000_060
	testPinnedPID = 1_000_000_061
	testHelperPID = 1_000_000_062
	testLatePID   = 1_000_000_063
	testOtherPID  = 1_000_000_099
	testCodexPath = "/fixture/pinned-codex"
)

// Fake group membership, signals and fork timing without reading the host
// process table or interrupting any process.
type fakeGenerationGroup struct {
	processes    map[int]processInfo
	paths        map[int]string
	attempts     map[int]int
	interrupts   map[int]int
	groupSignals []syscall.Signal
	scans        int
	graceChecks  int
	beforeScan   func(*fakeGenerationGroup)
	beforeCheck  func(*fakeGenerationGroup, int)
	leaderErr    error
	scanErr      error
	checkErr     error
	killErr      error
	interruptErr error
	ignoreINT    bool
	survivesKill bool
}

func newFakeGenerationGroup(pinned bool) *fakeGenerationGroup {
	group := &fakeGenerationGroup{
		processes:  make(map[int]processInfo),
		paths:      make(map[int]string),
		attempts:   make(map[int]int),
		interrupts: make(map[int]int),
	}
	group.add(testLeaderPID, 1, "/fixture/launcher")
	group.add(testHelperPID, testLeaderPID, "/fixture/helper")
	if pinned {
		group.add(testPinnedPID, testHelperPID, testCodexPath)
	}
	return group
}

func (group *fakeGenerationGroup) add(pid, parent int, executable string) {
	group.processes[pid] = processInfo{pid: pid, parentPID: parent, groupID: testLeaderPID, sessionID: testLeaderPID, startTime: uint64(pid)}
	group.paths[pid] = executable
}

func (group *fakeGenerationGroup) leaderExited() (bool, error) {
	return group.processes[testLeaderPID].exited, group.leaderErr
}

func (group *fakeGenerationGroup) stopLeader() error {
	leader := group.processes[testLeaderPID]
	leader.stopped = true
	group.processes[testLeaderPID] = leader
	return nil
}

func (group *fakeGenerationGroup) listProcesses() ([]processInfo, error) {
	group.scans++
	if group.beforeScan != nil {
		group.beforeScan(group)
	}
	var processes []processInfo
	for _, process := range group.processes {
		processes = append(processes, process)
	}
	return processes, group.scanErr
}

func (group *fakeGenerationGroup) executable(pid int) (string, error) {
	if path, ok := group.paths[pid]; ok {
		return path, nil
	}
	return "", os.ErrNotExist
}

func (group *fakeGenerationGroup) process(pid int) (processInfo, error) {
	if pid != testLeaderPID && len(group.groupSignals) == 0 {
		group.graceChecks++
	}
	if group.beforeCheck != nil {
		group.beforeCheck(group, pid)
	}
	if group.checkErr != nil {
		return processInfo{}, group.checkErr
	}
	if process, ok := group.processes[pid]; ok {
		return process, nil
	}
	return processInfo{}, os.ErrNotExist
}

func (group *fakeGenerationGroup) interrupt(process processInfo, _ string) error {
	group.attempts[process.pid]++
	if group.interruptErr != nil {
		return group.interruptErr
	}
	group.interrupts[process.pid]++
	if !group.ignoreINT {
		process.exited = true
		group.processes[process.pid] = process
	}
	return nil
}

func (group *fakeGenerationGroup) signal(sig syscall.Signal) error {
	group.groupSignals = append(group.groupSignals, sig)
	if sig == syscall.SIGKILL && group.killErr != nil {
		return group.killErr
	}
	for pid, process := range group.processes {
		if process.groupID != testLeaderPID {
			continue
		}
		if sig == syscall.SIGSTOP {
			process.stopped = true
		}
		if sig == syscall.SIGKILL && !group.survivesKill {
			process.exited = true
		}
		group.processes[pid] = process
	}
	return nil
}

func TestGenerationGroupEPERM(t *testing.T) {
	for _, testCase := range []struct {
		name      string
		signalErr error
		live      bool
		scanErr   error
	}{
		{"only zombies", unix.EPERM, false, nil},
		{"live helper", unix.EPERM, true, nil},
		{"failed census", unix.EPERM, false, errors.New("census unavailable")},
		{"leader check failed", errors.Join(unix.EPERM, unix.ECHILD), false, nil},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			group := newFakeGenerationGroup(false)
			group.beforeScan = func(group *fakeGenerationGroup) {
				switch group.scans {
				case 1:
					// The first SIGKILL succeeded. Deny the next send.
					group.killErr = testCase.signalErr
				case 2:
					// Only a fresh census after the denial can see this change.
					if testCase.live {
						group.add(testLatePID, testLeaderPID, "/fixture/helper")
					}
					group.scanErr = testCase.scanErr
				}
			}
			census := generationCensus{group: group, leaderPID: testLeaderPID}
			_, err := waitForGenerationGroup(&census, syscall.SIGKILL)
			if runtime.GOOS == "darwin" && testCase.signalErr == unix.EPERM && !testCase.live && testCase.scanErr == nil {
				if err != nil || group.scans != 2 {
					t.Fatalf("zombie group after repeated SIGKILL: %v (%d scans)", err, group.scans)
				}
			} else if !errors.Is(err, unix.EPERM) {
				t.Fatalf("shutdown = %v, want EPERM", err)
			}
		})
	}
}

func TestCodexGenerationSignalShutdown(t *testing.T) {
	for _, sig := range []syscall.Signal{syscall.SIGTERM, syscall.SIGINT, syscall.SIGHUP} {
		t.Run(sig.String(), func(t *testing.T) {
			group := newFakeGenerationGroup(true)
			// Keep Codex alive through both discovery scans. Its first
			// wait poll models a graceful exit after exactly one SIGINT.
			group.ignoreINT = true
			group.beforeCheck = func(group *fakeGenerationGroup, pid int) {
				if pid == testPinnedPID && group.interrupts[pid] == 1 {
					process := group.processes[pid]
					process.exited = true
					group.processes[pid] = process
				}
			}
			err := monitorTestGroup(group, sig)
			if supervisorExitStatus(err) != 3 || group.interrupts[testPinnedPID] != 1 || group.interrupts[testHelperPID] != 0 {
				t.Fatalf("clean interruption = %v, targeted signals = %v", err, group.interrupts)
			}
			assertTestGroupTerminated(t, group)
		})
	}
}

func TestCodexGenerationEscalation(t *testing.T) {
	for _, testCase := range []struct {
		name           string
		setUp          func(*fakeGenerationGroup)
		wantDiagnostic string
		unsafe         bool
	}{
		{"ignores SIGINT", func(group *fakeGenerationGroup) { group.ignoreINT = true }, "grace period", false},
		{"late pinned exec", func(group *fakeGenerationGroup) {
			group.beforeScan = func(group *fakeGenerationGroup) {
				if group.scans == 3 {
					group.add(testLatePID, testHelperPID, testCodexPath)
				}
			}
		}, "remained at escalation", true},
		{"failed enumeration", func(group *fakeGenerationGroup) { group.scanErr = errors.New("census unavailable") }, "census unavailable", true},
		{"failed group SIGKILL", func(group *fakeGenerationGroup) { group.killErr = errors.New("SIGKILL denied") }, "SIGKILL denied", true},
		{"unconfirmed termination", func(group *fakeGenerationGroup) { group.survivesKill = true }, "could not confirm", true},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			group := newFakeGenerationGroup(true)
			testCase.setUp(group)
			err := monitorTestGroup(group, syscall.SIGTERM)
			var unknown *unknownCodexAuth
			if supervisorExitStatus(err) != 4 || !errors.As(err, &unknown) ||
				unknown.publicationUnsafe != testCase.unsafe || !strings.Contains(err.Error(), testCase.wantDiagnostic) {
				t.Fatalf("shutdown = %v, want status 4 with %q (unsafe = %v)", err, testCase.wantDiagnostic, testCase.unsafe)
			}
			if group.groupSignals[len(group.groupSignals)-1] != syscall.SIGKILL {
				t.Fatal("the private group missed SIGKILL")
			}
			if group.killErr == nil && !group.survivesKill {
				assertTestGroupTerminated(t, group)
			}
			if testCase.name == "ignores SIGINT" && group.graceChecks < 2 {
				t.Fatal("escalation skipped the grace period")
			}
			if testCase.name == "failed enumeration" && len(group.attempts) != 0 {
				t.Fatal("an incomplete census was used for targeted delivery")
			}
		})
	}
}

func TestCodexGenerationSecondScanFindsPinnedExec(t *testing.T) {
	group := newFakeGenerationGroup(false)
	group.beforeScan = func(group *fakeGenerationGroup) {
		if group.scans == 2 {
			group.add(testLatePID, testHelperPID, testCodexPath)
		}
	}
	err := monitorTestGroup(group, syscall.SIGTERM)
	if supervisorExitStatus(err) != 3 || group.interrupts[testLatePID] != 1 {
		t.Fatalf("shutdown = %v, interrupt counts = %v", err, group.interrupts)
	}
	assertTestGroupTerminated(t, group)
}

func TestCodexGenerationLeavesOtherGroupsAlone(t *testing.T) {
	group := newFakeGenerationGroup(true)
	group.ignoreINT = true
	group.beforeCheck = func(group *fakeGenerationGroup, pid int) {
		if pid == testPinnedPID {
			process := group.processes[pid]
			process.groupID = testOtherPID
			group.processes[pid] = process
		}
	}
	err := monitorTestGroup(group, syscall.SIGTERM)
	var unknown *unknownCodexAuth
	if !errors.As(err, &unknown) || !unknown.publicationUnsafe || group.processes[testPinnedPID].exited {
		t.Fatalf("shutdown of a moved descendant = %v, process = %+v", err, group.processes[testPinnedPID])
	}
	if !group.processes[testHelperPID].exited || !group.processes[testLeaderPID].exited {
		t.Fatal("an owned group member survived teardown")
	}
}

func TestCodexGenerationReconcilesAncestryAndGroups(t *testing.T) {
	for _, testCase := range []struct {
		name  string
		move  func(*fakeGenerationGroup)
		after int
	}{
		{"new session in parent tree", func(group *fakeGenerationGroup) {
			helper := group.processes[testHelperPID]
			helper.groupID, helper.sessionID = testHelperPID, testHelperPID
			group.processes[testHelperPID] = helper
		}, 1},
		{"new group after reparenting in the session", func(group *fakeGenerationGroup) {
			helper := group.processes[testHelperPID]
			helper.groupID, helper.parentPID = testHelperPID, 1
			group.processes[testHelperPID] = helper
		}, 1},
		{"observed helper leaves both lists", func(group *fakeGenerationGroup) {
			helper := group.processes[testHelperPID]
			helper.groupID, helper.sessionID, helper.parentPID = testHelperPID, testHelperPID, 1
			group.processes[testHelperPID] = helper
		}, 2},
	} {
		t.Run(testCase.name, func(t *testing.T) {
			group := newFakeGenerationGroup(false)
			group.add(testOtherPID, 1, testCodexPath)
			unrelated := group.processes[testOtherPID]
			unrelated.groupID, unrelated.sessionID = testOtherPID, testOtherPID
			group.processes[testOtherPID] = unrelated
			group.beforeScan = func(group *fakeGenerationGroup) {
				if group.scans == testCase.after {
					testCase.move(group)
				}
			}
			err := monitorTestGroup(group, syscall.SIGTERM)
			var unknown *unknownCodexAuth
			if !errors.As(err, &unknown) || !unknown.publicationUnsafe || !strings.Contains(err.Error(), "private generation group") {
				t.Fatalf("result with cross-group helper = %v, want unsafe shutdown", err)
			}
			if len(group.attempts) != 0 || group.processes[testHelperPID].exited || group.processes[testOtherPID].exited ||
				!group.processes[testLeaderPID].exited {
				t.Fatalf("unexpected shutdown targets: attempts = %v, processes = %+v", group.attempts, group.processes)
			}
		})
	}
}

func TestCodexGenerationInterruptsReparentedGroupMembers(t *testing.T) {
	for _, exited := range []bool{false, true} {
		group := newFakeGenerationGroup(true)
		leader, pinned := group.processes[testLeaderPID], group.processes[testPinnedPID]
		leader.exited, pinned.parentPID = exited, 1
		group.processes[testLeaderPID], group.processes[testPinnedPID] = leader, pinned
		signals := make(chan os.Signal, 1)
		wantStatus := 0
		if !exited {
			signals <- syscall.SIGHUP
			wantStatus = 3
		}
		err := monitorCodexGeneration(group, testLeaderPID, testCodexPath, signals, time.Second)
		if supervisorExitStatus(err) != wantStatus || group.interrupts[testPinnedPID] != 1 {
			t.Fatalf("reparented pinned member (leader exited: %v) = %v, deliveries = %v", exited, err, group.interrupts)
		}
		assertTestGroupTerminated(t, group)
	}
}

func TestCodexGenerationShellSession(t *testing.T) {
	for _, outcome := range []string{"exited", "PID reused", "survived"} {
		t.Run(outcome, func(t *testing.T) {
			group := newFakeGenerationGroup(true)
			group.add(testLatePID, testPinnedPID, testCodexPath)
			var killedAt time.Time
			group.beforeScan = func(group *fakeGenerationGroup) {
				tool := group.processes[testLatePID]
				switch group.scans {
				case 1:
					tool.groupID, tool.sessionID = tool.pid, tool.pid
				case 2:
					tool.parentPID = 1
					switch outcome {
					case "exited":
						tool.exited = true
					case "PID reused":
						tool.startTime++
					}
					for _, pid := range []int{testPinnedPID, testHelperPID, testLeaderPID} {
						process := group.processes[pid]
						process.exited = true
						group.processes[pid] = process
					}
				}
				group.processes[tool.pid] = tool
				if killedAt.IsZero() && len(group.groupSignals) > 0 &&
					group.groupSignals[len(group.groupSignals)-1] == syscall.SIGKILL {
					killedAt = time.Now()
				}
			}
			err := monitorCodexGeneration(group, testLeaderPID, testCodexPath, nil, time.Second)
			published := false
			err = publishGenerationCredential(true, err, func() error {
				published = true
				return nil
			})
			if len(group.attempts) != 0 {
				t.Fatalf("targeted signals = %v", group.attempts)
			}
			if outcome == "survived" {
				if supervisorExitStatus(err) != 4 || published || killedAt.IsZero() || time.Since(killedAt) < codexKillGrace {
					t.Fatalf("surviving shell = %v, published = %v, first SIGKILL census = %v", err, published, killedAt)
				}
			} else if supervisorExitStatus(err) != 0 || !published {
				t.Fatalf("completed shell = %v, published = %v", err, published)
			}
		})
	}
}

func TestCodexGenerationRemembersOwnedProcessesThroughNormalExit(t *testing.T) {
	for _, outcome := range []string{"survived", "exited during reconciliation"} {
		t.Run(outcome, func(t *testing.T) {
			group := newFakeGenerationGroup(false)
			group.beforeScan = func(group *fakeGenerationGroup) {
				switch group.scans {
				case 1:
					leader := group.processes[testLeaderPID]
					leader.exited = true
					group.processes[testLeaderPID] = leader
				case 2:
					helper := group.processes[testHelperPID]
					helper.parentPID, helper.groupID, helper.sessionID = 1, testHelperPID, testHelperPID
					group.processes[testHelperPID] = helper
				}
			}
			checks := 0
			group.beforeCheck = func(group *fakeGenerationGroup, pid int) {
				if pid == testHelperPID && len(group.groupSignals) > 0 && group.groupSignals[len(group.groupSignals)-1] == syscall.SIGKILL {
					checks++
					if checks == 2 && outcome == "exited during reconciliation" {
						delete(group.processes, pid)
					}
				}
			}
			err := monitorCodexGeneration(group, testLeaderPID, testCodexPath, nil, time.Second)
			if checks < 2 {
				t.Fatalf("only %d post-kill identity checks", checks)
			}
			if outcome == "survived" {
				var unknown *unknownCodexAuth
				if !errors.As(err, &unknown) || !unknown.publicationUnsafe || !strings.Contains(err.Error(), "final reconciliation") {
					t.Fatalf("bootstrap exit with a surviving escaped helper = %v", err)
				}
			} else if err != nil {
				t.Fatalf("bootstrap exit after escaped helper exited = %v", err)
			}
		})
	}
}

func TestCodexGenerationRechecksReparentedSessionMember(t *testing.T) {
	group := newFakeGenerationGroup(false)
	// Only the session ID in the Darwin or Linux table ties this new group
	// to the generation. It is still listed in both SIGKILL censuses.
	helper := group.processes[testHelperPID]
	helper.parentPID, helper.groupID = 1, testHelperPID
	group.processes[testHelperPID] = helper
	leader := group.processes[testLeaderPID]
	leader.exited = true
	group.processes[testLeaderPID] = leader
	checkErr := errors.New("unreadable session member")
	group.beforeCheck = func(group *fakeGenerationGroup, pid int) {
		if pid == testHelperPID {
			group.checkErr = checkErr
		}
	}
	err := monitorCodexGeneration(group, testLeaderPID, testCodexPath, nil, time.Second)
	var unknown *unknownCodexAuth
	if !errors.Is(err, checkErr) || !errors.As(err, &unknown) || !unknown.publicationUnsafe {
		t.Fatalf("unverified reparented session member = %v", err)
	}
}

func FuzzGenerationCensusRemembersEscapedIdentity(f *testing.F) {
	f.Add(uint64(123), uint64(123), true)
	f.Add(uint64(123), uint64(124), false)
	f.Fuzz(func(t *testing.T, start, current uint64, reparented bool) {
		group := newFakeGenerationGroup(false)
		helper := group.processes[testHelperPID]
		helper.startTime, helper.groupID = start, helper.pid
		if reparented {
			helper.parentPID = 1 // Only the private session identifies the helper.
		} else {
			helper.sessionID = helper.pid // Only the parent tree identifies it.
		}
		group.processes[helper.pid] = helper
		census := generationCensus{group: group, leaderPID: testLeaderPID}
		members, err := census.scan()
		if err != nil || len(members) != 1 || members[0].pid != testLeaderPID || !census.known[helper.identity()] {
			t.Fatalf("first census = %v, %v, remembered %v", members, err, census.known)
		}
		// Once the parent is outside both the private session and the
		// leader's tree, only a matching identity can link its new child.
		original := helper.identity()
		helper.parentPID, helper.sessionID, helper.startTime = 1, helper.pid, current
		group.processes[helper.pid] = helper
		group.add(testLatePID, helper.pid, testCodexPath)
		child := group.processes[testLatePID]
		child.groupID, child.sessionID = helper.pid, helper.pid
		group.processes[child.pid] = child
		if _, err := census.scan(); err != nil || census.known[original] != (start == current) ||
			census.known[child.identity()] != (start == current) || (start != current && len(census.known) != 0) {
			t.Fatalf("second census = %v, remembered %v", err, census.known)
		}
	})
}

func TestCodexGenerationSkipsGraceAfterUnconfirmedDelivery(t *testing.T) {
	for _, deliveryErr := range []error{errCodexInterruptUnconfirmed, unix.ENOSYS, unix.EPERM} {
		t.Run(deliveryErr.Error(), func(t *testing.T) {
			group := newFakeGenerationGroup(true)
			group.interruptErr = deliveryErr
			census := generationCensus{group: group, leaderPID: testLeaderPID}
			delivered := make(map[processIdentity]bool)
			if _, err := interruptPrivateCodex(&census, testCodexPath, delivered); !errors.Is(err, deliveryErr) || len(delivered) != 0 {
				t.Fatalf("delivery = %v, counted deliveries = %v", err, delivered)
			}
			group = newFakeGenerationGroup(true)
			group.interruptErr = deliveryErr
			group.beforeScan = func(group *fakeGenerationGroup) {
				if group.scans == 2 && len(group.groupSignals) == 0 {
					t.Error("failed delivery triggered another discovery pass before escalation")
				}
			}
			err := monitorTestGroup(group, syscall.SIGTERM)
			var unknown *unknownCodexAuth
			if !errors.As(err, &unknown) || !unknown.publicationUnsafe || !errors.Is(err, deliveryErr) ||
				group.attempts[testPinnedPID] != 1 || group.graceChecks != 0 {
				t.Fatalf("unconfirmed shutdown = %v, attempts = %v, grace checks = %d", err, group.attempts, group.graceChecks)
			}
			assertTestGroupTerminated(t, group)
		})
	}
	group := newFakeGenerationGroup(true)
	group.ignoreINT = true
	group.beforeScan = func(group *fakeGenerationGroup) {
		if group.scans == 2 {
			group.add(testLatePID, testHelperPID, testCodexPath)
			group.interruptErr = errCodexInterruptUnconfirmed
		}
	}
	err := monitorTestGroup(group, syscall.SIGTERM)
	var unknown *unknownCodexAuth
	if !errors.As(err, &unknown) || !unknown.publicationUnsafe || !errors.Is(err, errCodexInterruptUnconfirmed) ||
		group.interrupts[testPinnedPID] != 1 || group.attempts[testLatePID] != 1 || group.graceChecks != 0 {
		t.Fatalf("mixed shutdown deliveries = %v, attempts = %v, deliveries = %v, grace checks = %d",
			err, group.attempts, group.interrupts, group.graceChecks)
	}
	assertTestGroupTerminated(t, group)
}

func TestCodexGenerationLeavesUnverifiedGroupAlone(t *testing.T) {
	group := newFakeGenerationGroup(true)
	group.leaderErr = unix.ECHILD
	err := monitorTestGroup(group, syscall.SIGTERM)
	var unknown *unknownCodexAuth
	if !errors.As(err, &unknown) || !unknown.publicationUnsafe || len(group.groupSignals) != 0 || len(group.interrupts) != 0 {
		t.Fatalf("shutdown without a waitable leader = %v, group signals = %v, interrupts = %v", err, group.groupSignals, group.interrupts)
	}
}

func monitorTestGroup(group *fakeGenerationGroup, sig syscall.Signal) error {
	signals := make(chan os.Signal, 1)
	signals <- sig
	return monitorCodexGeneration(group, testLeaderPID, testCodexPath, signals, 55*time.Millisecond)
}

func assertTestGroupTerminated(t *testing.T, group *fakeGenerationGroup) {
	t.Helper()
	for _, process := range group.processes {
		if !process.exited {
			t.Fatalf("test process %d survived private-group teardown", process.pid)
		}
	}
}
