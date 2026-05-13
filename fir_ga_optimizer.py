"""
FIR Filter Design & GA-Based Fixed-Point Optimization for FPGA
==============================================================
Demonstrates:
  1. Baseline FIR design (scipy)
  2. Genetic Algorithm (pure NumPy) for fixed-point coefficient search
  3. Synthesizable Verilog generation from optimized coefficients

Fitness function balances:
  - Frequency response fidelity  (minimize L2 error vs ideal)
  - Hardware complexity           (minimize popcount of all coefficients)
"""

import numpy as np
from scipy import signal
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. BASELINE FIR DESIGN
# ─────────────────────────────────────────────

def design_fir(num_taps: int, cutoff_hz: float, sample_rate_hz: float) -> np.ndarray:
    """Return ideal floating-point FIR coefficients (Kaiser window, low-pass)."""
    nyq = sample_rate_hz / 2.0
    normalised = cutoff_hz / nyq          # 0 < normalised < 1
    coeffs = signal.firwin(num_taps, normalised, window="hamming")
    return coeffs


def frequency_response(coeffs: np.ndarray, n_fft: int = 1024):
    """Return (frequencies, magnitude) of the filter's frequency response."""
    w, h = signal.freqz(coeffs, worN=n_fft)
    return w, np.abs(h)


# ─────────────────────────────────────────────
# 2. QUANTISATION HELPERS
# ─────────────────────────────────────────────

def quantise(float_coeffs: np.ndarray, n_bits: int) -> np.ndarray:
    """
    Naive rounding to a signed fixed-point representation with n_bits total
    (1 sign bit + (n_bits-1) fractional bits).
    Returns integer-valued array in [-2^(n_bits-1), 2^(n_bits-1)-1].
    """
    scale = 2 ** (n_bits - 1)
    clipped = np.clip(float_coeffs, -1.0, 1.0 - 1.0 / scale)
    return np.round(clipped * scale).astype(np.int32)


def int_to_float(int_coeffs: np.ndarray, n_bits: int) -> np.ndarray:
    """Convert fixed-point integers back to floating-point for response eval."""
    scale = 2 ** (n_bits - 1)
    return int_coeffs.astype(np.float64) / scale


def popcount_total(int_coeffs: np.ndarray, n_bits: int) -> int:
    """
    Count total number of '1' bits across all coefficients (hardware complexity proxy).
    Fewer 1-bits ↔ fewer partial products ↔ smaller/faster FPGA multiplier trees.
    """
    total = 0
    mask = (1 << n_bits) - 1
    for c in int_coeffs:
        bits = int(c) & mask           # interpret as unsigned two's-complement
        total += bin(bits).count("1")
    return total


# ─────────────────────────────────────────────
# 3. GENETIC ALGORITHM (pure NumPy)
# ─────────────────────────────────────────────

class GeneticOptimizer:
    """
    Evolves fixed-point FIR coefficients to minimise a combined fitness:

        F = alpha * freq_error  +  beta * hw_cost

    where
        freq_error = mean squared magnitude error vs ideal response
        hw_cost    = total popcount / max_possible_bits  (normalised to [0,1])

    Parameters
    ----------
    ideal_float   : ideal floating-point coefficients
    n_bits        : fixed-point word-length
    pop_size      : population size
    generations   : number of evolutionary generations
    mutation_rate : probability of flipping a single bit per gene
    alpha, beta   : trade-off weights (freq fidelity vs HW complexity)
    """

    def __init__(
        self,
        ideal_float: np.ndarray,
        n_bits: int = 12,
        pop_size: int = 120,
        generations: int = 300,
        mutation_rate: float = 0.02,
        alpha: float = 1.0,
        beta: float = 0.15,
        elite_frac: float = 0.10,
        tournament_k: int = 5,
    ):
        self.ideal_float   = ideal_float
        self.n_bits        = n_bits
        self.n_taps        = len(ideal_float)
        self.pop_size      = pop_size
        self.generations   = generations
        self.mutation_rate = mutation_rate
        self.alpha         = alpha
        self.beta          = beta
        self.elite_frac    = elite_frac
        self.tournament_k  = tournament_k

        # Pre-compute ideal frequency response (reference)
        _, self.ideal_mag = frequency_response(ideal_float)

        # Quantisation bounds
        self.lo = -(2 ** (n_bits - 1))
        self.hi =  (2 ** (n_bits - 1)) - 1

        # Seed the initial population around the naive quantised solution
        self.population = self._init_population()

    # ── Initialisation ───────────────────────────────────────────────────────

    def _init_population(self) -> np.ndarray:
        """
        Half the population starts at naively-rounded integers ± small noise;
        the other half is random (aids diversity / escaping local minima).
        """
        naive = quantise(self.ideal_float, self.n_bits)
        half  = self.pop_size // 2

        # Neighbourhood of naive solution
        noise = np.random.randint(-3, 4, size=(half, self.n_taps))
        near  = np.clip(naive + noise, self.lo, self.hi).astype(np.int32)

        # Random solutions
        rand  = np.random.randint(self.lo, self.hi + 1,
                                  size=(self.pop_size - half, self.n_taps),
                                  dtype=np.int32)
        return np.vstack([near, rand])

    # ── Fitness ──────────────────────────────────────────────────────────────

    def _fitness(self, individual: np.ndarray) -> float:
        """
        Lower fitness = better.

        freq_error : L2 distance between candidate and ideal magnitude spectra,
                     normalised by number of frequency bins.
        hw_cost    : fraction of bits that are '1' across all coefficients.
                     Acts as a proxy for FPGA LUT / DSP usage.
        """
        float_c = int_to_float(individual, self.n_bits)
        _, mag   = frequency_response(float_c)
        freq_err = np.mean((mag - self.ideal_mag) ** 2)

        max_bits = self.n_bits * self.n_taps
        hw_cost  = popcount_total(individual, self.n_bits) / max_bits

        return self.alpha * freq_err + self.beta * hw_cost

    def _evaluate_population(self) -> np.ndarray:
        return np.array([self._fitness(ind) for ind in self.population])

    # ── Selection ────────────────────────────────────────────────────────────

    def _tournament_select(self, fitnesses: np.ndarray) -> np.ndarray:
        """Pick one parent via tournament selection."""
        idx  = np.random.choice(self.pop_size, self.tournament_k, replace=False)
        best = idx[np.argmin(fitnesses[idx])]
        return self.population[best].copy()

    # ── Crossover ────────────────────────────────────────────────────────────

    def _crossover(self, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        """Uniform crossover: each gene independently chosen from either parent."""
        mask = np.random.rand(self.n_taps) < 0.5
        child = np.where(mask, p1, p2)
        return child

    # ── Mutation ─────────────────────────────────────────────────────────────

    def _mutate(self, individual: np.ndarray) -> np.ndarray:
        """
        Bit-flip mutation: for each coefficient, randomly flip one bit with
        probability mutation_rate.  Operating at the bit level mirrors how
        hardware designers tune coefficient representations.
        """
        child = individual.copy()
        for i in range(self.n_taps):
            if np.random.rand() < self.mutation_rate:
                bit  = np.random.randint(0, self.n_bits)
                child[i] ^= (1 << bit)
                child[i]  = int(np.clip(child[i], self.lo, self.hi))
        return child

    # ── Main loop ────────────────────────────────────────────────────────────

    def run(self) -> np.ndarray:
        n_elite = max(1, int(self.elite_frac * self.pop_size))
        best_individual = None
        best_fitness    = np.inf

        for gen in range(self.generations):
            fitnesses = self._evaluate_population()

            # Track global best
            gen_best_idx = int(np.argmin(fitnesses))
            if fitnesses[gen_best_idx] < best_fitness:
                best_fitness    = fitnesses[gen_best_idx]
                best_individual = self.population[gen_best_idx].copy()

            # Elitism: carry top-N directly to next generation
            elite_idx  = np.argsort(fitnesses)[:n_elite]
            new_pop    = [self.population[i].copy() for i in elite_idx]

            # Fill the rest via selection → crossover → mutation
            while len(new_pop) < self.pop_size:
                p1    = self._tournament_select(fitnesses)
                p2    = self._tournament_select(fitnesses)
                child = self._crossover(p1, p2)
                child = self._mutate(child)
                new_pop.append(child)

            self.population = np.array(new_pop, dtype=np.int32)

            if (gen + 1) % 50 == 0:
                print(f"  Gen {gen+1:4d}/{self.generations}  "
                      f"best_fitness={best_fitness:.6f}")

        return best_individual


# ─────────────────────────────────────────────
# 4. VERILOG GENERATION
# ─────────────────────────────────────────────

def generate_verilog(
    int_coeffs: np.ndarray,
    n_bits: int,
    data_width: int = 16,
    module_name: str = "fir_filter",
) -> str:
    """
    Emit a fully synthesisable, pipelined FIR filter Verilog module.

    Architecture: Direct-form transposed (shift-register + MAC chain).
    Each coefficient is embedded as a signed constant — no general multiplier
    is inferred for zero coefficients, saving DSP blocks on the FPGA.
    """
    n_taps      = len(int_coeffs)
    acc_width   = data_width + n_bits + int(np.ceil(np.log2(n_taps))) + 1
    coeff_width = n_bits

    lines = []
    lines.append(f"// FIR Filter — {n_taps} taps, {coeff_width}-bit coefficients")
    lines.append(f"// Generated by fir_ga_optimizer.py (GA-optimised fixed-point)")
    lines.append(f"// Data width : {data_width} bits")
    lines.append(f"// Accumulator: {acc_width} bits")
    lines.append("")
    lines.append(f"module {module_name} (")
    lines.append("    input  wire                      clk,")
    lines.append("    input  wire                      rst_n,")
    lines.append(f"    input  wire signed [{data_width-1}:0] data_in,")
    lines.append(f"    output reg  signed [{data_width-1}:0] data_out")
    lines.append(");")
    lines.append("")

    # Coefficient parameters
    lines.append("    // ── Coefficients (fixed-point, two's-complement) ──")
    for i, c in enumerate(int_coeffs):
        # Format as signed literal for readability
        val = int(c)
        if val < 0:
            unsigned_val = val + (1 << coeff_width)
        else:
            unsigned_val = val
        lines.append(
            f"    localparam signed [{coeff_width-1}:0] C{i} = "
            f"{coeff_width}'sh{unsigned_val:0{(coeff_width+3)//4}X};  // {val}"
        )
    lines.append("")

    # Shift register
    lines.append("    // ── Sample shift register ──")
    lines.append(f"    reg signed [{data_width-1}:0] sr [0:{n_taps-1}];")
    lines.append("")

    # Accumulator wires for each tap
    lines.append("    // ── Partial products ──")
    lines.append(f"    wire signed [{acc_width-1}:0] pp [0:{n_taps-1}];")
    lines.append("")
    for i in range(n_taps):
        if int(int_coeffs[i]) == 0:
            # Constant-zero: no multiplier synthesised
            lines.append(
                f"    assign pp[{i}] = {acc_width}'sd0;  // C{i}=0 — no resource used"
            )
        else:
            lines.append(
                f"    assign pp[{i}] = "
                f"$signed({{{{({acc_width}-{data_width}){{sr[{i}][{data_width-1}]}}}}, sr[{i}]}}) "
                f"* $signed({{{{({acc_width}-{coeff_width}){{C{i}[{coeff_width-1}]}}}}, C{i}}});"
            )
    lines.append("")

    # Accumulator summation tree
    lines.append("    // ── Accumulation ──")
    lines.append(f"    wire signed [{acc_width-1}:0] acc;")
    if n_taps == 1:
        lines.append("    assign acc = pp[0];")
    else:
        expr = " + ".join(f"pp[{i}]" for i in range(n_taps))
        lines.append(f"    assign acc = {expr};")
    lines.append("")

    # Sequential logic
    lines.append("    integer k;")
    lines.append("    always @(posedge clk or negedge rst_n) begin")
    lines.append("        if (!rst_n) begin")
    lines.append(f"            for (k = 0; k < {n_taps}; k = k+1)")
    lines.append("                sr[k] <= 0;")
    lines.append(f"            data_out <= 0;")
    lines.append("        end else begin")
    lines.append("            // Shift new sample in")
    lines.append(f"            sr[0] <= data_in;")
    lines.append(f"            for (k = 1; k < {n_taps}; k = k+1)")
    lines.append("                sr[k] <= sr[k-1];")
    lines.append("            // Truncate accumulator to output width (round-to-zero)")
    lines.append(
        f"            data_out <= acc[{acc_width-1}:{acc_width-data_width}];"
    )
    lines.append("        end")
    lines.append("    end")
    lines.append("")
    lines.append("endmodule")

    return "\n".join(lines)


# ─────────────────────────────────────────────
# 5. COMPARISON & REPORTING
# ─────────────────────────────────────────────

def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def print_summary(
    ideal_float   : np.ndarray,
    naive_int     : np.ndarray,
    ga_int        : np.ndarray,
    n_bits        : int,
):
    _, ideal_mag = frequency_response(ideal_float)

    naive_float   = int_to_float(naive_int, n_bits)
    _, naive_mag  = frequency_response(naive_float)
    naive_rmse    = rmse(naive_mag, ideal_mag)
    naive_bits    = popcount_total(naive_int, n_bits)

    ga_float      = int_to_float(ga_int, n_bits)
    _, ga_mag     = frequency_response(ga_float)
    ga_rmse       = rmse(ga_mag, ideal_mag)
    ga_bits       = popcount_total(ga_int, n_bits)

    max_bits = n_bits * len(ideal_float)

    print("\n" + "═" * 60)
    print("         FREQUENCY RESPONSE COMPARISON")
    print("═" * 60)
    print(f"{'Metric':<35} {'Naive':>10} {'GA-Opt':>10}")
    print("─" * 60)
    print(f"{'RMSE vs ideal magnitude':<35} {naive_rmse:>10.6f} {ga_rmse:>10.6f}")
    print(f"{'Total 1-bits (HW complexity)':<35} {naive_bits:>10d} {ga_bits:>10d}")
    print(f"{'Bit density (%)':<35} "
          f"{100*naive_bits/max_bits:>9.1f}% "
          f"{100*ga_bits/max_bits:>9.1f}%")
    print("─" * 60)
    rmse_improvement = (naive_rmse - ga_rmse) / naive_rmse * 100
    bits_reduction   = (naive_bits - ga_bits) / naive_bits * 100
    print(f"RMSE improvement   : {rmse_improvement:+.2f}%")
    print(f"Bit-count reduction: {bits_reduction:+.2f}%  "
          f"(→ fewer FPGA DSP/LUT resources)")
    print("═" * 60 + "\n")


# ─────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────

def main():
    # ── Design parameters (edit freely) ──────────────────────────────────────
    SAMPLE_RATE_HZ  = 48_000   # Hz
    CUTOFF_HZ       = 8_000    # Hz  (low-pass cutoff)
    NUM_TAPS        = 31       # odd → linear-phase symmetry
    N_BITS          = 12       # fixed-point word-length (incl. sign)

    # GA hyper-parameters
    POP_SIZE        = 120
    GENERATIONS     = 300
    MUTATION_RATE   = 0.025
    ALPHA           = 1.0      # weight on frequency error
    BETA            = 0.04     # weight on hardware complexity (smaller = more fidelity)

    VERILOG_FILE    = "fir_optimised.v"

    print("=" * 60)
    print("  FIR GA Optimizer — FPGA-ready fixed-point design")
    print("=" * 60)
    print(f"  Sample rate : {SAMPLE_RATE_HZ} Hz")
    print(f"  Cutoff      : {CUTOFF_HZ} Hz")
    print(f"  Taps        : {NUM_TAPS}")
    print(f"  Word length : {N_BITS} bits")
    print()

    # Step 1 — ideal coefficients
    print("[1/4] Designing ideal FIR filter …")
    ideal = design_fir(NUM_TAPS, CUTOFF_HZ, SAMPLE_RATE_HZ)
    print(f"      Coefficients range: [{ideal.min():.4f}, {ideal.max():.4f}]")

    # Step 2 — naive quantisation baseline
    print("[2/4] Naive fixed-point quantisation (rounding) …")
    naive_int = quantise(ideal, N_BITS)

    # Step 3 — GA optimisation
    print(f"[3/4] Running Genetic Algorithm "
          f"(pop={POP_SIZE}, gen={GENERATIONS}) …")
    ga = GeneticOptimizer(
        ideal_float   = ideal,
        n_bits        = N_BITS,
        pop_size      = POP_SIZE,
        generations   = GENERATIONS,
        mutation_rate = MUTATION_RATE,
        alpha         = ALPHA,
        beta          = BETA,
    )
    ga_int = ga.run()

    # Step 4 — report
    print_summary(ideal, naive_int, ga_int, N_BITS)

    # Step 5 — Verilog generation
    print("[4/4] Generating Verilog …")
    verilog = generate_verilog(ga_int, N_BITS, data_width=16)

    with open(VERILOG_FILE, "w") as f:
        f.write(verilog)
    print(f"      Saved → {VERILOG_FILE}\n")

    print("─" * 60)
    print("  GENERATED VERILOG MODULE")
    print("─" * 60)
    print(verilog)


if __name__ == "__main__":
    main()
