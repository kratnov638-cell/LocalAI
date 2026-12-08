package hwprofile

import "fmt"

const (
	preloadReserveMinimum = uint64(4 << 30)
)

// ModelRAMDecisionFor reports whether the complete GGUF can be loaded into
// process-owned RAM while preserving memory for Windows, the runtime and
// inference working buffers. The policy uses currently available physical
// memory rather than an arbitrary model-size ceiling.
func ModelRAMDecisionFor(totalRAM, availableRAM, modelBytes uint64) (bool, string) {
	if totalRAM == 0 || availableRAM == 0 {
		return false, "physical-memory information is unavailable"
	}
	if modelBytes == 0 {
		return false, "model file size is zero"
	}
	reserve := totalRAM / 16
	if reserve < preloadReserveMinimum {
		reserve = preloadReserveMinimum
	}
	if availableRAM < modelBytes || availableRAM-modelBytes < reserve {
		return false, fmt.Sprintf("insufficient available physical RAM: model %.2f GiB, available %.2f GiB, required reserve %.2f GiB", float64(modelBytes)/(1<<30), float64(availableRAM)/(1<<30), float64(reserve)/(1<<30))
	}
	return true, fmt.Sprintf("model fits in physical RAM with %.2f GiB reserved", float64(reserve)/(1<<30))
}

// PreloadDecisionFor is retained for existing callers; new code should use
// ModelRAMDecisionFor to make the required resident-memory behavior explicit.
func PreloadDecisionFor(totalRAM, availableRAM, modelBytes uint64) (bool, string) {
	return ModelRAMDecisionFor(totalRAM, availableRAM, modelBytes)
}

// ShouldPreloadModel applies the resident-RAM policy to the current host.
func ShouldPreloadModel(modelBytes uint64) (bool, string) {
	total, available := memoryStatus()
	return ModelRAMDecisionFor(total, available, modelBytes)
}
