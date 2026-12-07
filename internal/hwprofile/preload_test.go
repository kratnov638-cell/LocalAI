package hwprofile

import "testing"

func TestPreloadDecisionFor32GiBModelLimit(t *testing.T) {
	const gib = uint64(1 << 30)
	if ok, reason := PreloadDecisionFor(32*gib, 26*gib, 20*gib); !ok {
		t.Fatalf("20 GiB model should preload on an idle 32 GiB host: %s", reason)
	}
	if ok, reason := PreloadDecisionFor(32*gib, 24*gib, 20*gib); !ok {
		t.Fatalf("20 GiB model should fit with exactly 4 GiB reserved: %s", reason)
	}
	if ok, _ := PreloadDecisionFor(32*gib, 23*gib, 20*gib); ok {
		t.Fatal("preload must preserve a 4 GiB reserve on a 32 GiB host")
	}
	if ok, _ := PreloadDecisionFor(32*gib, 26*gib, 20*gib+1); ok {
		t.Fatal("model above the 20 GiB limit must not preload on a 32 GiB host")
	}
	if ok, _ := PreloadDecisionFor(32*gib, 21*gib, 20*gib); ok {
		t.Fatal("preload must preserve the 4 GiB minimum reserve")
	}
}

func TestPreloadDecisionFor64GiBUsesAvailableMemory(t *testing.T) {
	const gib = uint64(1 << 30)
	if ok, reason := PreloadDecisionFor(64*gib, 56*gib, 50*gib); !ok {
		t.Fatalf("50 GiB model should fit with a 4 GiB reserve: %s", reason)
	}
	if ok, _ := PreloadDecisionFor(64*gib, 53*gib, 50*gib); ok {
		t.Fatal("preload must preserve the 4 GiB reserve on a 64 GiB host")
	}
}

func TestPreloadDecisionForUnknownMemory(t *testing.T) {
	if ok, _ := PreloadDecisionFor(0, 0, 1<<30); ok {
		t.Fatal("preload must be disabled when physical memory is unknown")
	}
}
