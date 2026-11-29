//go:build darwin || linux

package main

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"unicode"
)

func TestPythonStartupCarrierNames(t *testing.T) {
	for name, want := range map[string]bool{
		// getpath forms (honored under -I -S, before the bootstrap)
		"python3.13._pth": true,
		"PYTHON3.13._PTH": true,
		"pybuilddir.txt":  true,
		"PyBuildDir.txt":  true,
		"pyvenv.cfg":      true,
		"PYVENV.CFG":      true,
		// site forms (honored by any site-enabled start)
		"evil.pth":                            true,
		"x.egg-link":                          true,
		"__editable___x_finder.py":            true,
		"sitecustomize":                       true,
		"sitecustomize.py":                    true,
		"sitecustomize.pyc":                   true,
		"sitecustomize.cpython-313-darwin.so": true,
		"sitecustomize.abi3.so":               true,
		"usercustomize":                       true,
		"usercustomize.cpython-313-x86_64-linux-gnu.so": true,
		// case variants that site and the import system do not honor; the
		// rule refuses them anyway because it matches names in any case
		"EVIL.PTH":         true,
		"SiteCustomize.py": true,
		"SITECUSTOMIZE":    true,
		// ordinary runtime names
		"python3.13":              false,
		"python3":                 false,
		"libpython3.13.dylib":     false,
		"Setup.local":             false,
		"site.py":                 false,
		"zipfile":                 false,
		"zipimport.py":            false,
		"sitecustomize_helper.py": false,
		"data.pth.txt":            false,
		"pythread.h":              false,
		"encodings":               false,
		"Modules":                 false,
		"lib":                     false,
		// the stdlib zip is positional (validateTrustedRuntimeLayout)
		"python313.zip": false,
	} {
		if got := isPythonStartupCarrierName(name); got != want {
			t.Errorf("isPythonStartupCarrierName(%q) = %t, want %t", name, got, want)
		}
	}
}

func TestStdlibZipNames(t *testing.T) {
	for name, want := range map[string]bool{
		"python313.zip":  true,
		"PYTHON313.ZIP":  true,
		"python313t.zip": true,
		"python314.zip":  true,
		"python3.zip":    true,
		"python313.ziq":  false,
		"python2.7.zip":  false,
		"libpython.zip":  false,
		"python313":      false,
		"zipimport.py":   false,
	} {
		if got := isStdlibZipName(name); got != want {
			t.Errorf("isStdlibZipName(%q) = %t, want %t", name, got, want)
		}
	}
}

// simpleFoldSpellings lists spellings of name in which each letter takes any
// member of its orbit under unicode.SimpleFold: both cases, plus U+017F for s
// and U+212A KELVIN SIGN for k. It returns the whole product when that holds
// at most 5000 spellings, and otherwise every spelling that changes one
// letter.
func simpleFoldSpellings(name string) []string {
	letters := []rune(name)
	orbits := make([][]rune, len(letters))
	product := 1
	for index, letter := range letters {
		orbits[index] = []rune{letter}
		for folded := unicode.SimpleFold(letter); folded != letter; folded = unicode.SimpleFold(folded) {
			orbits[index] = append(orbits[index], folded)
		}
		product *= len(orbits[index])
	}
	if product > 5000 {
		var spellings []string
		for index, orbit := range orbits {
			for _, member := range orbit {
				changed := slices.Clone(letters)
				changed[index] = member
				spellings = append(spellings, string(changed))
			}
		}
		return spellings
	}
	spellings := []string{""}
	for _, orbit := range orbits {
		next := make([]string, 0, len(spellings)*len(orbit))
		for _, spelling := range spellings {
			for _, member := range orbit {
				next = append(next, spelling+string(member))
			}
		}
		spellings = next
	}
	return spellings
}

func reportAdmitted(t *testing.T, rule string, admitted []string, total int) {
	t.Helper()
	if len(admitted) > 0 {
		t.Errorf("%s admitted %d of %d simple-fold spellings, first %v",
			rule, len(admitted), total, admitted[:min(5, len(admitted))])
	}
}

// TestSimpleFoldOrbitsOfASCIILetters pins the orbit table the tests above
// plant from. The provisioner's Python tests hold the same table and check it
// against str.casefold, so both sides plant the same spellings.
func TestSimpleFoldOrbitsOfASCIILetters(t *testing.T) {
	for letter := 'a'; letter <= 'z'; letter++ {
		want := []rune{letter, unicode.ToUpper(letter)}
		switch letter {
		case 'k':
			want = append(want, '\u212a')
		case 's':
			want = append(want, '\u017f')
		}
		got := []rune{letter}
		for member := unicode.SimpleFold(letter); member != letter; member = unicode.SimpleFold(member) {
			got = append(got, member)
		}
		slices.Sort(got)
		slices.Sort(want)
		if !slices.Equal(got, want) {
			t.Errorf("unicode.SimpleFold orbit of %q is %+q, want %+q", letter, got, want)
		}
	}
}

func TestStartupNameRulesMatchEverySimpleFoldSpelling(t *testing.T) {
	for name, want := range map[string]int{"modules": 192, "lib": 8, "lib64": 8} {
		if got := len(simpleFoldSpellings(name)); got != want {
			t.Fatalf("%s has %d simple-fold spellings, want %d", name, got, want)
		}
	}
	var admitted []string
	total := 0
	for _, carrier := range []struct{ stem, literal, tail string }{
		{"", "pyvenv.cfg", ""},
		{"", "pybuilddir.txt", ""},
		{"", "sitecustomize", ""},
		{"", "usercustomize", ""},
		{"x", ".pth", ""},
		{"x", "._pth", ""},
		{"x", ".egg-link", ""},
		{"", "__editable__", "x"},
		{"", "sitecustomize.", "py"},
		{"", "usercustomize.", "so"},
	} {
		for _, spelling := range simpleFoldSpellings(carrier.literal) {
			name := carrier.stem + spelling + carrier.tail
			total++
			if !isPythonStartupCarrierName(name) {
				admitted = append(admitted, fmt.Sprintf("%+q", name))
			}
		}
	}
	reportAdmitted(t, "isPythonStartupCarrierName", admitted, total)
	admitted, total = nil, 0
	for _, spelling := range simpleFoldSpellings("python313.zip") {
		total++
		if !isStdlibZipName(spelling) {
			admitted = append(admitted, fmt.Sprintf("%+q", spelling))
		}
	}
	reportAdmitted(t, "isStdlibZipName", admitted, total)
}

// getpath opens Modules/Setup.local and the nested lib directories through
// the file system, and the default macOS file system resolves a name from
// every spelling simple folding groups with it. The layout rule refuses each
// spelling in each position it checks, one plant at a time, since such a
// file system keeps one of them per directory.
func TestTrustedRuntimeLayoutRefusesEverySimpleFoldSpelling(t *testing.T) {
	var admitted []string
	total := 0
	for _, position := range []struct {
		directory string
		names     []string
		file      bool
	}{
		{".", []string{"modules"}, false},
		{"bin", []string{"modules"}, true},
		{"lib", []string{"modules", "lib", "lib64"}, false},
		{"lib64", []string{"modules", "lib", "lib64"}, false},
	} {
		root, interpreter := newLayoutRuntime(t, "bin/python3.13")
		directory := filepath.Join(root, position.directory)
		if err := os.MkdirAll(directory, 0o700); err != nil {
			t.Fatal(err)
		}
		for _, name := range position.names {
			for _, spelling := range simpleFoldSpellings(name) {
				planted := filepath.Join(directory, spelling)
				var err error
				if position.file {
					err = os.WriteFile(planted, []byte("\n"), 0o600)
				} else {
					err = os.Mkdir(planted, 0o700)
				}
				if err != nil {
					t.Fatal(err)
				}
				total++
				err = validateTrustedRuntimeLayout(root, interpreter)
				if err == nil || !strings.Contains(err.Error(), "forbidden startup") {
					admitted = append(admitted, fmt.Sprintf("%+q", filepath.Join(position.directory, spelling)))
				}
				if err := os.Remove(planted); err != nil {
					t.Fatal(err)
				}
			}
		}
		if err := validateTrustedRuntimeLayout(root, interpreter); err != nil {
			t.Fatalf("layout must pass once every plant is gone: %v", err)
		}
	}
	reportAdmitted(t, "validateTrustedRuntimeLayout", admitted, total)
}

// newLayoutRuntime builds <temp>/runtime with the interpreter at the given
// slash-separated path and a stdlib under lib/. validateTrustedRuntimeLayout
// checks owners and modes only for a lib/ or lib64/ above the runtime root,
// and the tree has none of its own, so these tests run under the production
// and fixture trust policies alike.
func newLayoutRuntime(t *testing.T, interpreterPath string) (string, string) {
	t.Helper()
	temporary, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	root := filepath.Join(temporary, "runtime")
	interpreter := filepath.Join(root, filepath.FromSlash(interpreterPath))
	for _, path := range []string{
		interpreter,
		filepath.Join(filepath.Dir(interpreter), "python3.13-config"),
		filepath.Join(root, "lib", "libpython3.13.dylib"),
		filepath.Join(root, "lib", "python3.13", "os.py"),
		filepath.Join(root, "lib", "python3.13", "config-3.13-darwin", "Setup.local"),
		filepath.Join(root, "lib", "python3.13", "site-packages", "pkg", "python313.zip"),
	} {
		if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte("\n"), 0o700); err != nil {
			t.Fatal(err)
		}
	}
	return root, interpreter
}

func plantLayoutPath(t *testing.T, root, relative string, directory bool) {
	t.Helper()
	path := filepath.Join(root, filepath.FromSlash(relative))
	if directory {
		if err := os.MkdirAll(path, 0o700); err != nil {
			t.Fatal(err)
		}
		return
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("\n"), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestTrustedRuntimeLayoutRefusesNonRegularEntryBesideInterpreter(t *testing.T) {
	for _, planted := range []string{
		"bin/Modules",
		"bin/Lib",
		"bin/lib",
		"bin/__pycache__",
	} {
		t.Run(planted, func(t *testing.T) {
			root, interpreter := newLayoutRuntime(t, "bin/python3.13")
			if err := validateTrustedRuntimeLayout(root, interpreter); err != nil {
				t.Fatalf("clean layout must pass before planting: %v", err)
			}
			plantLayoutPath(t, root, planted, true)
			err := validateTrustedRuntimeLayout(root, interpreter)
			if err == nil || !strings.Contains(err.Error(), "must hold only regular files") {
				t.Fatalf("expected interpreter-directory refusal for %s, got %v", planted, err)
			}
		})
	}
}

func TestTrustedRuntimeLayoutRefusesStdlibZipSlot(t *testing.T) {
	for _, carrier := range []struct {
		interpreter string
		path        string
		directory   bool
	}{
		{"bin/python3.13", "lib/python313.zip", false},
		{"bin/python3.13", "lib/PYTHON313.ZIP", false},
		{"bin/python3.13", "lib/python313t.zip", false},
		{"bin/python3.13", "lib/python313.zip", true},
		{"bin/python3.13", "lib64/python313.zip", false},
		// getpath's search for the stdlib zip runs up from the interpreter's
		// directory and does not stop at the runtime root, so lib/ of every
		// ancestor up to / counts. Paths starting with ../ land beside the
		// runtime root, still inside the test's temporary directory.
		{"opt/bin/python3.13", "opt/lib/python313.zip", false},
		{"opt/bin/python3.13", "lib/python313.zip", false},
		{"bin/python3.13", "../lib/python313.zip", false},
		{"opt/bin/python3.13", "../lib64/PYTHON313.ZIP", false},
	} {
		t.Run(carrier.interpreter+" "+carrier.path, func(t *testing.T) {
			root, interpreter := newLayoutRuntime(t, carrier.interpreter)
			if err := validateTrustedRuntimeLayout(root, interpreter); err != nil {
				t.Fatalf("clean layout must pass before planting: %v", err)
			}
			plantLayoutPath(t, root, carrier.path, carrier.directory)
			err := validateTrustedRuntimeLayout(root, interpreter)
			if err == nil || !strings.Contains(err.Error(), "forbidden startup") {
				t.Fatalf("expected stdlib zip refusal for %s, got %v", carrier.path, err)
			}
		})
	}
}

// getpath treats <directory>/Modules/Setup.local as a build tree in the
// directory it takes as the interpreter's: bin/ on Linux and on some macOS
// builds, the runtime root on macOS builds that derive it from libpython's
// location. The uv / python-build-standalone 3.14.0 macOS build starts its
// prefix search in lib/, so a lib entry there moves sys.prefix; the rule also
// refuses lib64 there as a guard. The real Setup.local under
// lib/python3.X/config-*/ stays accepted.
func TestTrustedRuntimeLayoutRefusesBuildTreeAndNestedLibraryMarkers(t *testing.T) {
	for _, planted := range []struct {
		path      string
		directory bool
	}{
		{"Modules/Setup.local", false},
		{"MODULES/SETUP.LOCAL", false},
		// U+017F LATIN SMALL LETTER LONG S folds with s; the default macOS
		// file system resolves Modules/Setup.local to this entry.
		{"Module\u017f/Setup.local", false},
		{"MODULE\u017f/SETUP.LOCAL", false},
		{"lib/Module\u017f/Setup.local", false},
		{"modules", false},
		{"Modules", true},
		{"bin/Modules", false},
		{"bin/MODULES", false},
		{"lib/Modules/Setup.local", false},
		{"lib64/modules", true},
		{"lib/lib/python313.zip", false},
		{"lib/LIB64/python3.13/os.py", false},
		{"lib64/lib", true},
	} {
		t.Run(planted.path, func(t *testing.T) {
			root, interpreter := newLayoutRuntime(t, "bin/python3.13")
			if err := validateTrustedRuntimeLayout(root, interpreter); err != nil {
				t.Fatalf("clean layout must pass before planting: %v", err)
			}
			plantLayoutPath(t, root, planted.path, planted.directory)
			err := validateTrustedRuntimeLayout(root, interpreter)
			if err == nil || !strings.Contains(err.Error(), "forbidden startup") {
				t.Fatalf("expected build-tree marker refusal for %s, got %v", planted.path, err)
			}
		})
	}
}

func TestTrustedRuntimeLayoutRefusesSymlinkBesideInterpreter(t *testing.T) {
	for _, target := range []string{"python3.13", "../lib"} {
		t.Run(target, func(t *testing.T) {
			root, interpreter := newLayoutRuntime(t, "bin/python3.13")
			if err := os.Symlink(target, filepath.Join(root, "bin", "link")); err != nil {
				t.Fatal(err)
			}
			err := validateTrustedRuntimeLayout(root, interpreter)
			if err == nil || !strings.Contains(err.Error(), "must hold only regular files") {
				t.Fatalf("expected interpreter-directory refusal for a symlink to %s, got %v", target, err)
			}
		})
	}
}

// getpath needs only search permission on lib/ to open lib/python3XY.zip, so
// a lib/ the supervisor cannot list could hide one.
func TestTrustedRuntimeLayoutRefusesUnreadableLibraryAboveRoot(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root reads a directory whatever its mode")
	}
	root, interpreter := newLayoutRuntime(t, "bin/python3.13")
	library := filepath.Join(filepath.Dir(root), "lib")
	if err := os.Mkdir(library, 0o700); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(library, 0o311); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(library, 0o700) })
	err := validateTrustedRuntimeLayout(root, interpreter)
	if err == nil || !strings.Contains(err.Error(), "could not inspect trusted Python library directory") {
		t.Fatalf("expected an unreadable library directory to refuse the runtime, got %v", err)
	}
}

// A lib/ above the runtime root that the caller can write, or that resolves
// into a directory the caller can write, could gain python3XY.zip after
// validation, and getpath would then take its parent as sys.prefix. The
// production policy also refuses these directories because the current
// user, not root, owns them.
func TestTrustedRuntimeLayoutRefusesUntrustedLibraryAboveRoot(t *testing.T) {
	for _, layout := range []struct {
		name     string
		target   string
		writable string
	}{
		{"writable directory", "", "lib"},
		{"symlink to a writable directory", "elsewhere", "elsewhere"},
		{"symlink into a writable directory", "shared/lib", "shared"},
	} {
		t.Run(layout.name, func(t *testing.T) {
			root, interpreter := newLayoutRuntime(t, "bin/python3.13")
			parent := filepath.Dir(root)
			library := filepath.Join(parent, "lib")
			if layout.target != "" {
				library = filepath.Join(parent, layout.target)
				if err := os.Symlink(layout.target, filepath.Join(parent, "lib")); err != nil {
					t.Fatal(err)
				}
			}
			if err := os.MkdirAll(library, 0o700); err != nil {
				t.Fatal(err)
			}
			if err := os.Chmod(filepath.Join(parent, layout.writable), 0o777); err != nil {
				t.Fatal(err)
			}
			err := validateTrustedRuntimeLayout(root, interpreter)
			if err == nil || !strings.Contains(err.Error(), "untrusted Python library directory above the runtime") {
				t.Fatalf("expected a writable library directory above the root to refuse the runtime, got %v", err)
			}
		})
	}
}

func TestTrustedRuntimeLayoutRefusesUnreadableRuntimeRoot(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root reads any directory")
	}
	root, interpreter := newLayoutRuntime(t, "bin/python3.13")
	if err := os.Chmod(root, 0o311); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(root, 0o700) })
	err := validateTrustedRuntimeLayout(root, interpreter)
	if err == nil || !strings.Contains(err.Error(), "could not inspect trusted Python runtime directory") {
		t.Fatalf("expected an unreadable runtime root to refuse the runtime, got %v", err)
	}
}

func TestTrustedRuntimeLayoutRefusesDanglingLibrarySymlinkAboveRoot(t *testing.T) {
	root, interpreter := newLayoutRuntime(t, "bin/python3.13")
	if err := os.Symlink("missing", filepath.Join(filepath.Dir(root), "lib64")); err != nil {
		t.Fatal(err)
	}
	err := validateTrustedRuntimeLayout(root, interpreter)
	if err == nil || !strings.Contains(err.Error(), "must resolve to a directory") {
		t.Fatalf("expected a dangling library symlink above the root to refuse the runtime, got %v", err)
	}
}
