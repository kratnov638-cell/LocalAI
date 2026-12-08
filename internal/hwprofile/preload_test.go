package hwprofile

import "testing"

func TestModelRAMDecisionForUsesAvailableMemoryWithoutFixedModelCap(t *testing.T) {
	const gib = uint64(1 << 30)
	if ok, reason := ModelRAMDecisionFor(32*gib, 26*gib, 20*gib); !ok {
		t.Fatalf("20 GiB model should fit on an idle 32 GiB host: %s", reason)
	}
	if ok, reason := ModelRAMDecisionFor(32*gib, 24*gib, 20*gib); !ok {
		t.Fatalf("20 GiB model should fit with exactly 4 GiB reserved: %s", reason)
	}
	if ok, _ := ModelRAMDecisionFor(32*gib, 23*gib, 20*gib); ok {
		t.Fatal("model load must preserve a 4 GiB reserve on a 32 GiB host")
	}
	if ok, reason := ModelRAMDecisionFor(32*gib, 26*gib, 21*gib); !ok {
		t.Fatalf("model above 20 GiB should be accepted when physical RAM budget permits: %s", reason)
	}
	if ok, _ := ModelRAMDecisionFor(32*gib, 21*gib, 20*gib); ok {
		t.Fatal("model load must preserve the 4 GiB minimum reserve")
	}
}

func TestModelRAMDecisionFor64GiBUsesAvailableMemory(t *testing.T) {
	const gib = uint64(1 << 30)
	if ok, reason := ModelRAMDecisionFor(64*gib, 56*gib, 50*gib); !ok {
		t.Fatalf("50 GiB model should fit with a 4 GiB reserve: %s", reason)
	}
	if ok, _ := ModelRAMDecisionFor(64*gib, 53*gib, 50*gib); ok {
		t.Fatal("model load must preserve the 4 GiB reserve on a 64 GiB host")
	}
}

func TestModelRAMDecisionForUnknownMemory(t *testing.T) {
	if ok, _ := ModelRAMDecisionFor(0, 0, 1<<30); ok {
		t.Fatal("model RAM loading must be disabled when physical memory is unknown")
	}
}
