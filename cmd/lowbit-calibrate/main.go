// lowbit-calibrate is an opt-in, offline calibration harness. It never writes
// model files and does not invoke the production model/runtime path.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/rand"
	"os"

	"localai/internal/experimental/lowbit"
	"localai/internal/gguf"
	"localai/internal/nativequant"
)

type metrics struct {
	RMSE   float64 `json:"rmse"`
	MaxAbs float64 `json:"max_abs"`
	Cosine float64 `json:"cosine"`
}
type report struct {
	Tensor          string                        `json:"tensor"`
	Type            string                        `json:"source_type"`
	Rows            int                           `json:"rows"`
	Cols            int                           `json:"cols"`
	SourceBytes     int                           `json:"source_bytes"`
	SymmetricBytes  int                           `json:"symmetric_3p5bpw_bytes"`
	AffineBytes     int                           `json:"affine_3p5bpw_bytes"`
	Block16Bytes    int                           `json:"block16_affine_3p5bpw_bytes,omitempty"`
	WeightSymmetric metrics                       `json:"weight_symmetric"`
	WeightAffine    metrics                       `json:"weight_affine"`
	WeightBlock16   *metrics                      `json:"weight_block16_affine,omitempty"`
	Projections     map[string]map[string]metrics `json:"projection_errors"`
}

type baselineInfo struct {
	Path           string `json:"path"`
	NativeDLL      string `json:"native_dll_version"`
	NativeSelected bool   `json:"native_selected"`
}

func main() {
	flag.Usage = func() {
		fmt.Fprintln(os.Stderr, "usage: go run ./cmd/lowbit-calibrate <model.gguf> [tensor ...]\nDefaults: blk.0.ffn_gate.weight blk.0.attn_qkv.weight blk.0.ffn_down.weight")
	}
	flag.Parse()
	if flag.NArg() < 1 {
		flag.Usage()
		os.Exit(2)
	}
	path := flag.Arg(0)
	names := []string{"blk.0.ffn_gate.weight", "blk.0.attn_qkv.weight", "blk.0.ffn_down.weight"}
	if flag.NArg() > 1 {
		names = flag.Args()[1:]
	}
	g, err := gguf.Open(path)
	if err != nil {
		fatal(err)
	}
	defer g.Close()
	nativeVersion := nativequant.NativeDLLVersion()
	baseline := baselineInfo{Path: "gguf.File.MatVec(workers=0)", NativeDLL: nativeVersion, NativeSelected: nativeVersion != "unavailable"}
	if !baseline.NativeSelected {
		baseline.Path += " portable Go fallback (native DLL unavailable/unsupported)"
	}
	out := make([]report, 0, len(names))
	for _, name := range names {
		t, ok := g.Tensors[name]
		if !ok {
			fmt.Fprintf(os.Stderr, "skip %s: tensor missing\n", name)
			continue
		}
		if len(t.Shape) != 2 || (t.Type != 12 && t.Type != 13 && t.Type != 14) {
			fmt.Fprintf(os.Stderr, "skip %s: expected Q4_K/Q5_K/Q6_K matrix, got type=%d shape=%v\n", name, t.Type, t.Shape)
			continue
		}
		rows, cols := int(t.Shape[0]), int(t.Shape[1])
		if cols%64 != 0 {
			fmt.Fprintf(os.Stderr, "skip %s: input width %d not divisible by 64\n", name, cols)
			continue
		}
		raw, e := g.TensorData(name)
		if e != nil {
			fatal(e)
		}
		source, e := gguf.Dequantize(raw, t.Type, rows*cols)
		if e != nil {
			fatal(e)
		}
		sym, e := lowbit.Encode(source)
		if e != nil {
			fatal(e)
		}
		symDecoded, e := lowbit.Decode(sym)
		if e != nil {
			fatal(e)
		}
		weightSymmetric := compare(source, symDecoded)
		symDecoded = nil
		aff, e := lowbit.EncodeAffine(source)
		if e != nil {
			fatal(e)
		}
		affDecoded, e := lowbit.DecodeAffine(aff)
		if e != nil {
			fatal(e)
		}
		affWeight := compare(source, affDecoded)
		affineBytes := len(aff)
		aff = nil
		r := report{Tensor: name, Type: map[uint32]string{12: "Q4_K", 13: "Q5_K", 14: "Q6_K"}[t.Type], Rows: rows, Cols: cols, SourceBytes: len(raw), SymmetricBytes: len(sym), AffineBytes: affineBytes, WeightSymmetric: weightSymmetric, WeightAffine: affWeight, Projections: map[string]map[string]metrics{}}
		var block16 []byte
		var block16Decoded []float32
		if cols%lowbit.Block16AffineSize == 0 {
			block16, e = lowbit.EncodeBlock16Affine(source)
			if e != nil {
				fatal(e)
			}
			block16Decoded, e = lowbit.DecodeBlock16Affine(block16)
			if e != nil {
				fatal(e)
			}
			m := compare(source, block16Decoded)
			r.Block16Bytes, r.WeightBlock16 = len(block16), &m
			block16Decoded = nil
		}
		mode := lowbit.ActivationQ8Group32
		if t.Type == 14 {
			mode = lowbit.ActivationQ15Group16
		}
		for _, kind := range []string{"synthetic", "calibrated_gaussian"} {
			vectors := makeVectors(source, rows, cols, kind)
			srcOut := make([]float32, rows*len(vectors))
			affSrcOut := make([]float32, rows*len(vectors))
			symOut := make([]float32, rows*len(vectors))
			affOut := make([]float32, rows*len(vectors))
			var block16Out []float32
			if len(block16) != 0 {
				block16Out = make([]float32, rows*len(vectors))
			}
			for vi, x := range vectors {
				baseOut, e := g.MatVec(name, x, 0)
				if e != nil {
					fatal(fmt.Errorf("source baseline MatVec %s: %w", name, e))
				}
				copy(srcOut[vi*rows:], baseOut)
				copy(affSrcOut[vi*rows:], affineMatVecGrouped(source, rows, cols, x, mode))
				sv, e := lowbit.MatVec(sym, rows, cols, x, mode)
				if e != nil {
					fatal(e)
				}
				copy(symOut[vi*rows:], sv)
				av := affineMatVecGrouped(affDecoded, rows, cols, x, mode)
				copy(affOut[vi*rows:], av)
				if len(block16) != 0 {
					bv, e := lowbit.MatVecBlock16Affine(block16, rows, cols, x, mode)
					if e != nil {
						fatal(e)
					}
					copy(block16Out[vi*rows:], bv)
				}
			}
			projection := map[string]metrics{"symmetric": compare(srcOut, symOut), "affine": compare(affSrcOut, affOut)}
			if len(block16) != 0 {
				projection["block16_affine_vs_native_source"] = compare(srcOut, block16Out)
			}
			r.Projections[kind] = projection
		}
		block16, block16Decoded = nil, nil
		out = append(out, r)
	}
	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(map[string]any{"warning": "offline tensor calibration only; this is not a model-quality or throughput pass; Block16Affine is a custom experimental format and is not official GGUF Q3_K", "source_baseline": baseline, "projection_comparison": map[string]string{"symmetric": "candidate versus native/portable gguf.File.MatVec source runtime baseline", "affine": "candidate versus grouped-float64 reference using source dequantized weights and the same Q8x32 or Q15x16 activation quantization/scales", "block16_affine_vs_native_source": "custom Block16Affine candidate versus native/portable gguf.File.MatVec source runtime baseline"}, "gaussian_calibration": "deterministic synthetic vectors use each tensor column's dequantized source-weight mean and standard deviation; these are synthetic proxies, not captured model activations", "results": out}); err != nil {
		fatal(err)
	}
}

func fatal(err error) { fmt.Fprintln(os.Stderr, err); os.Exit(1) }
func compare(a, b []float32) metrics {
	if len(a) != len(b) || len(a) == 0 {
		return metrics{}
	}
	var se, aa, bb, ab float64
	mx := float64(0)
	for i := range a {
		d := float64(a[i] - b[i])
		se += d * d
		aa += float64(a[i]) * float64(a[i])
		bb += float64(b[i]) * float64(b[i])
		ab += float64(a[i]) * float64(b[i])
		if math.Abs(d) > mx {
			mx = math.Abs(d)
		}
	}
	cos := 0.0
	if aa > 0 && bb > 0 {
		cos = ab / math.Sqrt(aa*bb)
	}
	return metrics{RMSE: math.Sqrt(se / float64(len(a))), MaxAbs: mx, Cosine: cos}
}
func makeVectors(w []float32, rows, cols int, kind string) [][]float32 {
	const count = 4
	out := make([][]float32, count)
	if kind == "synthetic" {
		for n := 0; n < count; n++ {
			x := make([]float32, cols)
			for i := range x {
				x[i] = float32(math.Sin(float64(i+1)*0.017+float64(n))*0.7 + math.Cos(float64(i+3)*0.003)*0.2)
			}
			out[n] = x
		}
		return out
	}
	mean, std := make([]float64, cols), make([]float64, cols)
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			mean[c] += float64(w[r*cols+c])
		}
	}
	for c := range mean {
		mean[c] /= float64(rows)
	}
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			d := float64(w[r*cols+c]) - mean[c]
			std[c] += d * d
		}
	}
	for c := range std {
		std[c] = math.Sqrt(std[c] / float64(rows))
		if std[c] < 1e-12 {
			std[c] = 1e-12
		}
	}
	rng := rand.New(rand.NewSource(0x35_2026))
	for n := 0; n < count; n++ {
		x := make([]float32, cols)
		for c := range x {
			x[c] = float32(mean[c] + rng.NormFloat64()*std[c])
		}
		out[n] = x
	}
	return out
}
func quantizedActivation(x []float32, mode lowbit.ActivationMode) ([]int32, []float32, int) {
	q := make([]int32, len(x))
	group := 32
	limit := 127
	if mode == lowbit.ActivationQ15Group16 {
		group = 16
		limit = 32767
	}
	scales := make([]float32, len(x)/group)
	for g := range scales {
		start := g * group
		mx := float32(0)
		for _, v := range x[start : start+group] {
			if a := float32(math.Abs(float64(v))); a > mx {
				mx = a
			}
		}
		s := float32(1)
		if mx > 1e-20 {
			s = mx / float32(limit)
		}
		scales[g] = s
		for i, v := range x[start : start+group] {
			z := int(math.RoundToEven(float64(v / s)))
			if z < -limit {
				z = -limit
			}
			if z > limit {
				z = limit
			}
			q[start+i] = int32(z)
		}
	}
	return q, scales, group
}

// affineMatVecGrouped keeps activation quantization and scale application
// grouped exactly like the selected v7 activation path. The affine-decoded
// weights remain floating point, so each group's dot is accumulated in float64.
func affineMatVecGrouped(w []float32, rows, cols int, x []float32, mode lowbit.ActivationMode) []float32 {
	qx, scales, group := quantizedActivation(x, mode)
	out := make([]float32, rows)
	for r := 0; r < rows; r++ {
		var sum float64
		for start, g := 0, 0; start < cols; start, g = start+group, g+1 {
			var dot float64
			for i := 0; i < group; i++ {
				dot += float64(w[r*cols+start+i]) * float64(qx[start+i])
			}
			sum += dot * float64(scales[g])
		}
		out[r] = float32(sum)
	}
	return out
}
