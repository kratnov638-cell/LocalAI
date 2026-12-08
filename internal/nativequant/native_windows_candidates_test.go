//go:build windows && amd64

package nativequant

import (
	"path/filepath"
	"testing"
)

func TestDLLCandidatesPreferAllV7ThenV6BeforeAnyV5(t *testing.T) {
	root := t.TempDir()
	cwd := filepath.Join(root, "working", "project")
	exeDir := filepath.Join(root, "portable", "bin")
	got := dllCandidatesFor("custom/native.dll", cwd, exeDir)
	if len(got) < 3 || got[0] != "custom/native.dll" {
		t.Fatalf("explicit DLL must remain first: %v", got)
	}
	firstV5, lastV6, lastV7, lastV9, firstV7 := -1, -1, -1, -1, -1
	for i, path := range got[1:] {
		switch filepath.Base(path) {
		case "native_quant_v9.dll":
			lastV9 = i + 1
		case "native_quant_v7.dll":
			lastV7 = i + 1
			if firstV7 < 0 {
				firstV7 = i + 1
			}
		case "native_quant_v6.dll":
			lastV6 = i + 1
		case "native_quant_v5.dll":
			if firstV5 < 0 {
				firstV5 = i + 1
			}
		}
	}
	if lastV9 < 0 || firstV7 < 0 || lastV9 >= firstV7 {
		t.Fatalf("all v9 paths must precede every v7 path: %v", got)
	}
	if firstV5 < 0 || lastV6 < 0 || lastV7 < 0 || lastV7 >= lastV6 || lastV6 >= firstV5 {
		t.Fatalf("all v7 paths must precede every v6 path and all v6 paths every v5 path: %v", got)
	}
	wantExeV7 := filepath.Join(exeDir, "engine", "native_quant_v7.dll")
	wantExeV6 := filepath.Join(exeDir, "engine", "native_quant_v6.dll")
	wantCwdV5 := filepath.Join(cwd, "engine", "native_quant_v5.dll")
	index := func(want string) int {
		for i, path := range got {
			if filepath.Clean(path) == filepath.Clean(want) {
				return i
			}
		}
		return -1
	}
	if index(wantExeV7) < 0 || index(wantExeV6) < 0 || index(wantCwdV5) < 0 || index(wantExeV7) >= index(wantExeV6) || index(wantExeV6) >= index(wantCwdV5) {
		t.Fatalf("portable exe v7/v6 must beat cwd v5: %v", got)
	}
}
