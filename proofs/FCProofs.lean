/-!
# Formal Lean 4 Verification of Proposition 1 & Corollary 1 (Contrastive Covariance Filtering — CCF)

Self-contained, zero-dependency, zero-`sorry` Lean 4 proof of every mathematical
claim in Proposition 1 and Corollary 1 of *"From Weight-Space Surgery to Contrastive Filtering"*:

1. **`fc_variational_optimal` & `fc_variational_optimal_ridge`**: For any linearly
   ordered field `F` (e.g. ℝ), any dimensions `r, d, nc, ng`, any `A, A', Δ : Mat F r d`,
   `Xc : Mat F d nc`, `Xg : Mat F d ng`, and `ε ≥ 0, μ ≥ 0`, if `A'` satisfies the
   ridge-regularized normal equations `A' (C_t + μ S_g) = A C_t` (where `C_t = Xc Xcᵀ + ε I`,
   `S_g = Xg Xgᵀ`), then
     `J_ε (A' + Δ) = J_ε A' + ‖Δ Xc‖_F² + ε ‖Δ‖_F² + μ ‖Δ Xg‖_F² ≥ J_ε A'`.
2. **`corollary_b_untouched` (Corollary 1)**: For any `B : Mat F m r`, scaling `s : F`,
   and unconstrained full-layer perturbation `Δ : Mat F m d`, if `A'` solves the CCF
   normal equations, then `ΔW' = s B A'` is globally optimal over all `Mat F m d`
   (leaving `B` untouched incurs zero suboptimality).
3. **`rayleigh_gate_eq_fc`**: In the generalized eigenbasis `Vᵀ Cp V = I`,
   `Vᵀ Ct V = diag(γ)` (with `V` invertible), the spectral gate
   `G_μ = Cp V diag(γ / (γ + μ)) Vᵀ` satisfies `G_μ (Ct + μ Cp) = Ct`, i.e.,
   `G_μ = Ct (Ct + μ Cp)⁻¹`.
4. **`rayleigh_gate_zero_eq_id`**: At `μ = 0` (with `γ_i ≠ 0`), `G_0 = I`.
5. **`total_forgetting_risk_monotone`**: For all `γ_i ≥ 0` and `0 ≤ μ₁ ≤ μ₂`
   (with `γ_i + μ₁ > 0`), the generalized-eigenbasis forgetting risk satisfies
     `∑_i (γ_i / (γ_i + μ₂))² a_i² ≤ ∑_i (γ_i / (γ_i + μ₁))² a_i² ≤ ∑_i a_i²`.
-/

namespace FCProofs

/-- Minimal linearly ordered field axioms (satisfied by ℝ and ℚ). -/
class OrderedField (F : Type) where
  zero : F
  one : F
  add : F → F → F
  neg : F → F
  mul : F → F → F
  inv : F → F
  le : F → F → Prop
  add_assoc : ∀ a b c, add (add a b) c = add a (add b c)
  add_comm : ∀ a b, add a b = add b a
  zero_add : ∀ a, add zero a = a
  add_neg : ∀ a, add a (neg a) = zero
  mul_assoc : ∀ a b c, mul (mul a b) c = mul a (mul b c)
  mul_comm : ∀ a b, mul a b = mul b a
  one_mul : ∀ a, mul one a = a
  left_distrib : ∀ a b c, mul a (add b c) = add (mul a b) (mul a c)
  mul_inv : ∀ a, a ≠ zero → mul a (inv a) = one
  le_refl : ∀ a, le a a
  le_trans : ∀ a b c, le a b → le b c → le a c
  add_le_add_left : ∀ a b c, le a b → le (add c a) (add c b)
  mul_nonneg : ∀ a b, le zero a → le zero b → le zero (mul a b)
  sq_nonneg : ∀ a, le zero (mul a a)
  inv_pos : ∀ a, le zero a → a ≠ zero → le zero (inv a)

section FieldLemmas
variable {F : Type} [OF : OrderedField F]

instance : OfNat F 0 where ofNat := OrderedField.zero
instance : OfNat F 1 where ofNat := OrderedField.one
instance : Add F where add := OrderedField.add
instance : Neg F where neg := OrderedField.neg
instance : Sub F where sub a b := OrderedField.add a (OrderedField.neg b)
instance : Mul F where mul := OrderedField.mul
instance : Div F where div a b := OrderedField.mul a (OrderedField.inv b)
instance : LE F where le := OrderedField.le

theorem add_assoc (a b c : F) : (a + b) + c = a + (b + c) := OrderedField.add_assoc a b c
theorem add_comm (a b : F) : a + b = b + a := OrderedField.add_comm a b
theorem zero_add (a : F) : 0 + a = a := OrderedField.zero_add a
theorem add_neg (a : F) : a + (-a) = 0 := OrderedField.add_neg a
theorem mul_assoc (a b c : F) : (a * b) * c = a * (b * c) := OrderedField.mul_assoc a b c
theorem mul_comm (a b : F) : a * b = b * a := OrderedField.mul_comm a b
theorem one_mul (a : F) : 1 * a = a := OrderedField.one_mul a
theorem left_distrib (a b c : F) : a * (b + c) = a * b + a * c := OrderedField.left_distrib a b c
theorem mul_inv (a : F) (ha : a ≠ 0) : a * OrderedField.inv a = 1 := OrderedField.mul_inv a ha
theorem le_refl (a : F) : a ≤ a := OrderedField.le_refl a
theorem le_trans {a b c : F} (h1 : a ≤ b) (h2 : b ≤ c) : a ≤ c := OrderedField.le_trans a b c h1 h2
theorem add_le_add_left (a b c : F) (h : a ≤ b) : c + a ≤ c + b := OrderedField.add_le_add_left a b c h
theorem mul_nonneg (a b : F) (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ a * b := OrderedField.mul_nonneg a b ha hb
theorem sq_nonneg (a : F) : 0 ≤ a * a := OrderedField.sq_nonneg a
theorem inv_pos (a : F) (ha : 0 ≤ a) (hne : a ≠ 0) : 0 ≤ OrderedField.inv a := OrderedField.inv_pos a ha hne
theorem sub_def (a b : F) : a - b = a + (-b) := rfl
theorem div_def (a b : F) : a / b = a * OrderedField.inv b := rfl

theorem add_zero (a : F) : a + 0 = a := by
  rw [add_comm, zero_add]

theorem mul_one (a : F) : a * 1 = a := by
  rw [mul_comm, one_mul]

theorem right_distrib (a b c : F) : (a + b) * c = a * c + b * c := by
  rw [mul_comm, left_distrib, mul_comm c a, mul_comm c b]

theorem mul_zero (a : F) : a * 0 = 0 := by
  have h : a * 0 + a * 0 = a * 0 + 0 := by
    rw [← left_distrib, add_zero, add_zero]
  have h2 := congrArg (fun x => x + (-(a * 0))) h
  rw [add_assoc, add_neg, add_zero] at h2
  rw [add_neg] at h2
  exact h2

theorem zero_mul (a : F) : 0 * a = 0 := by
  rw [mul_comm, mul_zero]

theorem neg_mul (a b : F) : (-a) * b = -(a * b) := by
  have h : a * b + (-a) * b = 0 := by
    rw [← right_distrib, add_neg, zero_mul]
  have h2 := congrArg (fun x => (-(a * b)) + x) h
  rw [← add_assoc, add_comm (-(a * b)) (a * b), add_neg, zero_add, add_zero] at h2
  exact h2

theorem mul_neg (a b : F) : a * (-b) = -(a * b) := by
  rw [mul_comm, neg_mul, mul_comm]

theorem inv_mul (a : F) (ha : a ≠ 0) : OrderedField.inv a * a = 1 := by
  rw [mul_comm, mul_inv a ha]

theorem add_le_add {a b c d : F} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d := by
  apply le_trans (b := b + c)
  · rw [add_comm a c, add_comm b c]
    exact add_le_add_left a b c h1
  · exact add_le_add_left c d b h2

theorem le_add_of_nonneg_right (a b : F) (hb : 0 ≤ b) : a ≤ a + b := by
  have h := add_le_add_left 0 b a hb
  rw [add_zero] at h
  exact h

theorem sub_nonneg_of_le {a b : F} (h : a ≤ b) : 0 ≤ b - a := by
  have h1 := add_le_add_left a b (-a) h
  rw [add_comm (-a) a, add_neg, add_comm (-a) b] at h1
  exact h1

theorem le_of_sub_nonneg {a b : F} (h : 0 ≤ b - a) : a ≤ b := by
  have h1 := add_le_add_left 0 (b - a) a h
  rw [add_zero, sub_def, add_comm a (b + (-a)), add_assoc, add_comm (-a) a, add_neg, add_zero] at h1
  exact h1

theorem mul_le_mul_of_nonneg_left {a b c : F} (h : a ≤ b) (hc : 0 ≤ c) : c * a ≤ c * b := by
  apply le_of_sub_nonneg
  have eq : c * b - c * a = c * (b - a) := by
    rw [sub_def, sub_def, left_distrib, mul_neg]
  rw [eq]
  exact mul_nonneg c (b - a) hc (sub_nonneg_of_le h)

theorem mul_le_mul_of_nonneg_right {a b c : F} (h : a ≤ b) (hc : 0 ≤ c) : a * c ≤ b * c := by
  rw [mul_comm a c, mul_comm b c]
  exact mul_le_mul_of_nonneg_left h hc

/-- Finite sum over `Fin n`. -/
def finSum : ∀ {n : Nat}, (Fin n → F) → F
  | 0, _ => 0
  | n + 1, f => finSum (fun i : Fin n => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩

theorem finSum_zero {n : Nat} : finSum (F := F) (fun _ : Fin n => (0 : F)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [finSum, ih, add_zero]

theorem finSum_add {n : Nat} (f g : Fin n → F) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => simp only [finSum, add_zero]
  | succ n ih =>
    simp only [finSum, ih]
    rw [add_assoc, ← add_assoc (finSum (fun i : Fin n => g i.castSucc)),
        add_comm (finSum (fun i : Fin n => g i.castSucc)),
        add_assoc, ← add_assoc]

theorem finSum_mul_left {n : Nat} (c : F) (f : Fin n → F) :
    c * finSum f = finSum (fun i => c * f i) := by
  induction n with
  | zero => simp only [finSum, mul_zero]
  | succ n ih => simp only [finSum, left_distrib, ih]

theorem finSum_mul_right {n : Nat} (f : Fin n → F) (c : F) :
    finSum f * c = finSum (fun i => f i * c) := by
  rw [mul_comm, finSum_mul_left]
  congr 1; funext i; exact mul_comm c (f i)

theorem finSum_comm {m n : Nat} (f : Fin m → Fin n → F) :
    finSum (fun i => finSum (fun j => f i j)) = finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero => simp only [finSum, finSum_zero]
  | succ m ih => simp only [finSum, ih, finSum_add]

theorem finSum_congr {n : Nat} {f g : Fin n → F} (h : ∀ i, f i = g i) :
    finSum f = finSum g := by
  congr 1; funext i; exact h i

theorem finSum_nonneg {n : Nat} (f : Fin n → F) (hf : ∀ i, 0 ≤ f i) :
    0 ≤ finSum f := by
  induction n with
  | zero => exact le_refl 0
  | succ n ih =>
    simp only [finSum]
    have h1 := ih (fun i => f i.castSucc) (fun i => hf i.castSucc)
    have h2 := hf ⟨n, Nat.lt_succ_self n⟩
    have h3 := add_le_add h1 h2
    rw [add_zero] at h3
    exact h3

theorem finSum_le_finSum {n : Nat} (f g : Fin n → F) (h : ∀ i, f i ≤ g i) :
    finSum f ≤ finSum g := by
  induction n with
  | zero => exact le_refl 0
  | succ n ih =>
    simp only [finSum]
    exact add_le_add (ih (fun i => f i.castSucc) (fun i => g i.castSucc) (fun i => h i.castSucc))
                     (h ⟨n, Nat.lt_succ_self n⟩)

theorem finSum_single {n : Nat} (k : Fin n) (f : Fin n → F) (h : ∀ i, i ≠ k → f i = 0) :
    finSum f = f k := by
  induction n with
  | zero => exact Fin.elim0 k
  | succ n ih =>
    simp only [finSum]
    by_cases hk : k.val = n
    · have hkeq : k = ⟨n, Nat.lt_succ_self n⟩ := Fin.ext hk
      have hzero : finSum (fun i : Fin n => f i.castSucc) = 0 := by
        rw [finSum_congr (fun i => h i.castSucc (by
          intro heq; rw [hkeq] at heq; exact Nat.ne_of_lt i.isLt (congrArg Fin.val heq)))]
        exact finSum_zero
      rw [hzero, zero_add, ← hkeq]
    · have hlt : k.val < n := Nat.lt_of_le_of_ne (Nat.lt_succ_iff.mp k.isLt) hk
      let k' : Fin n := ⟨k.val, hlt⟩
      have hkeq : k = k'.castSucc := Fin.ext rfl
      have hlast : f ⟨n, Nat.lt_succ_self n⟩ = 0 :=
        h ⟨n, Nat.lt_succ_self n⟩ (fun heq => hk (congrArg Fin.val heq).symm)
      rw [hlast, add_zero]
      have hsub : ∀ i : Fin n, i ≠ k' → f i.castSucc = 0 := fun i hi =>
        h i.castSucc (fun heq => hi (Fin.ext (by
          have hv : i.castSucc.val = k.val := congrArg Fin.val heq
          exact hv)))
      rw [ih k' (fun i => f i.castSucc) hsub, ← hkeq]

/-! ### Matrices over `F` -/

abbrev Mat (F : Type) (m n : Nat) := Fin m → Fin n → F

def matAdd {m n : Nat} (A B : Mat F m n) : Mat F m n := fun i j => A i j + B i j
def matSub {m n : Nat} (A B : Mat F m n) : Mat F m n := fun i j => A i j - B i j
def matScale {m n : Nat} (c : F) (A : Mat F m n) : Mat F m n := fun i j => c * A i j
def matMul {m k n : Nat} (A : Mat F m k) (B : Mat F k n) : Mat F m n :=
  fun i j => finSum (fun t => A i t * B t j)
def matTrans {m n : Nat} (A : Mat F m n) : Mat F n m := fun i j => A j i
def matId (n : Nat) : Mat F n n := fun i j => if i = j then 1 else 0
def matDiag {n : Nat} (d : Fin n → F) : Mat F n n := fun i j => if i = j then d i else 0

def frobSq {m n : Nat} (A : Mat F m n) : F :=
  finSum (fun i => finSum (fun j => A i j * A i j))

def frobInner {m n : Nat} (A B : Mat F m n) : F :=
  finSum (fun i => finSum (fun j => A i j * B i j))

theorem frobSq_nonneg {m n : Nat} (A : Mat F m n) : 0 ≤ frobSq A :=
  finSum_nonneg _ (fun i => finSum_nonneg _ (fun j => sq_nonneg (A i j)))

theorem matMul_assoc {m k p n : Nat} (A : Mat F m k) (B : Mat F k p) (C : Mat F p n) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  funext i j
  simp only [matMul]
  calc finSum (fun t => finSum (fun s => A i s * B s t) * C t j)
      = finSum (fun t => finSum (fun s => (A i s * B s t) * C t j)) :=
          finSum_congr (fun t => finSum_mul_right _ _)
    _ = finSum (fun s => finSum (fun t => (A i s * B s t) * C t j)) := finSum_comm _
    _ = finSum (fun s => finSum (fun t => A i s * (B s t * C t j))) :=
          finSum_congr (fun s => finSum_congr (fun t => mul_assoc _ _ _))
    _ = finSum (fun s => A i s * finSum (fun t => B s t * C t j)) :=
          finSum_congr (fun s => (finSum_mul_left _ _).symm)

theorem matMul_id_right {m n : Nat} (A : Mat F m n) : matMul A (matId n) = A := by
  funext i j
  simp only [matMul, matId]
  rw [finSum_single j]
  · simp only [ite_true, mul_one]
  · intro t ht; simp only [ht, ite_false, mul_zero]

theorem matMul_id_left {m n : Nat} (A : Mat F m n) : matMul (matId m) A = A := by
  funext i j
  simp only [matMul, matId]
  rw [finSum_single i]
  · simp only [ite_true, one_mul]
  · intro t ht; simp only [Ne.symm ht, ite_false, zero_mul]

theorem matMul_add_left {m k n : Nat} (A B : Mat F m k) (C : Mat F k n) :
    matMul (matAdd A B) C = matAdd (matMul A C) (matMul B C) := by
  funext i j
  simp only [matMul, matAdd, ← finSum_add]
  exact finSum_congr (fun t => right_distrib _ _ _)

theorem matMul_add_right {m k n : Nat} (A : Mat F m k) (B C : Mat F k n) :
    matMul A (matAdd B C) = matAdd (matMul A B) (matMul A C) := by
  funext i j
  simp only [matMul, matAdd, ← finSum_add]
  exact finSum_congr (fun t => left_distrib _ _ _)

theorem matMul_scale_right {m k n : Nat} (c : F) (A : Mat F m k) (B : Mat F k n) :
    matMul A (matScale c B) = matScale c (matMul A B) := by
  funext i j
  simp only [matMul, matScale, finSum_mul_left]
  exact finSum_congr (fun t => by
    rw [← mul_assoc, mul_comm (A i t) c, mul_assoc])

theorem matDiag_mul_diag {n : Nat} (a b : Fin n → F) :
    matMul (matDiag a) (matDiag b) = matDiag (fun i => a i * b i) := by
  funext i j
  simp only [matMul, matDiag]
  by_cases hij : i = j
  · subst hij
    rw [finSum_single i]
    · simp only [ite_true]
    · intro t ht; simp only [Ne.symm ht, ite_false, zero_mul]
  · simp only [hij, ite_false]
    have h0 : finSum (fun t => (if i = t then a i else 0) * (if t = j then b t else 0))
              = finSum (fun _ : Fin n => (0 : F)) := by
      apply finSum_congr; intro t
      by_cases hit : i = t
      · subst hit; simp only [ite_true, hij, ite_false, mul_zero]
      · simp only [hit, ite_false, zero_mul]
    rw [h0, finSum_zero]

theorem frobSq_add {m n : Nat} (U V : Mat F m n) :
    frobSq (matAdd U V) = frobSq U + frobSq V + (frobInner U V + frobInner U V) := by
  simp only [frobSq, frobInner, matAdd]
  have hterm : ∀ i j, (U i j + V i j) * (U i j + V i j) =
      (U i j * U i j + V i j * V i j) + (U i j * V i j + U i j * V i j) := by
    intro i j
    rw [left_distrib, right_distrib, right_distrib, mul_comm (V i j) (U i j)]
    calc (U i j * U i j + U i j * V i j) + (U i j * V i j + V i j * V i j)
        = U i j * U i j + (U i j * V i j + (U i j * V i j + V i j * V i j)) := add_assoc _ _ _
      _ = U i j * U i j + (V i j * V i j + (U i j * V i j + U i j * V i j)) := by
            rw [← add_assoc (U i j * V i j), add_comm (U i j * V i j + U i j * V i j) (V i j * V i j)]
      _ = (U i j * U i j + V i j * V i j) + (U i j * V i j + U i j * V i j) := (add_assoc _ _ _).symm
  rw [finSum_congr (fun i => finSum_congr (fun j => hterm i j))]
  simp only [finSum_add]

theorem frobInner_matMul_right {r d n : Nat} (U V : Mat F r d) (X : Mat F d n) :
    frobInner (matMul U X) (matMul V X) = frobInner (matMul U (matMul X (matTrans X))) V := by
  simp only [frobInner, matMul, matTrans]
  apply finSum_congr; intro i
  calc finSum (fun j => finSum (fun t => U i t * X t j) * finSum (fun s => V i s * X s j))
      = finSum (fun j => finSum (fun t => finSum (fun s => (U i t * X t j) * (V i s * X s j)))) := by
          apply finSum_congr; intro j
          rw [finSum_mul_right]
          exact finSum_congr (fun t => finSum_mul_left _ _)
    _ = finSum (fun t => finSum (fun j => finSum (fun s => (U i t * X t j) * (V i s * X s j)))) :=
          finSum_comm _
    _ = finSum (fun t => finSum (fun s => finSum (fun j => (U i t * (X t j * X s j)) * V i s))) := by
          apply finSum_congr; intro t
          rw [finSum_comm]
          apply finSum_congr; intro s
          apply finSum_congr; intro j
          rw [mul_comm (V i s) (X s j), ← mul_assoc, mul_assoc (U i t) (X t j) (X s j)]
    _ = finSum (fun s => finSum (fun t => finSum (fun j => (U i t * (X t j * X s j)) * V i s))) :=
          finSum_comm _
    _ = finSum (fun s => finSum (fun t => U i t * finSum (fun j => X t j * X s j)) * V i s) := by
          apply finSum_congr; intro s
          rw [finSum_mul_right]
          apply finSum_congr; intro t
          rw [← finSum_mul_right, ← finSum_mul_left]

theorem frobInner_zero_left {m n : Nat} (B : Mat F m n) :
    frobInner (fun _ _ => (0 : F)) B = 0 := by
  simp only [frobInner, zero_mul, finSum_zero]

/-!
## Theorem 1: Exact Variational Optimality of FC (Proposition 1, Part 1)
-/

def fcObjective {r d nc ng : Nat}
    (A : Mat F r d) (Xc : Mat F d nc) (Xg : Mat F d ng) (μ : F) (Ap : Mat F r d) : F :=
  frobSq (matMul (matSub Ap A) Xc) + μ * frobSq (matMul Ap Xg)

theorem fc_variational_identity {r d nc ng : Nat}
    (A Ap Δ : Mat F r d) (Xc : Mat F d nc) (Xg : Mat F d ng) (μ : F)
    (hNormal : matMul Ap (matAdd (matMul Xc (matTrans Xc)) (matScale μ (matMul Xg (matTrans Xg))))
               = matMul A (matMul Xc (matTrans Xc))) :
    fcObjective A Xc Xg μ (matAdd Ap Δ)
      = fcObjective A Xc Xg μ Ap
        + (frobSq (matMul Δ Xc) + μ * frobSq (matMul Δ Xg)) := by
  unfold fcObjective
  have hSub : matSub (matAdd Ap Δ) A = matAdd (matSub Ap A) Δ := by
    funext i j; simp only [matSub, matAdd, sub_def]
    rw [add_comm (Ap i j) (Δ i j), add_assoc, add_comm (Δ i j) (Ap i j + (-(A i j)))]
  rw [hSub, matMul_add_left, matMul_add_left, frobSq_add, frobSq_add]
  have hCross : frobInner (matMul (matSub Ap A) Xc) (matMul Δ Xc)
                + μ * frobInner (matMul Ap Xg) (matMul Δ Xg) = 0 := by
    rw [frobInner_matMul_right, frobInner_matMul_right]
    have hSc : matMul (matSub Ap A) (matMul Xc (matTrans Xc))
               = matSub (matMul Ap (matMul Xc (matTrans Xc))) (matMul A (matMul Xc (matTrans Xc))) := by
      funext i j; simp only [matMul, matSub, sub_def]
      rw [finSum_congr (fun t => by rw [right_distrib, neg_mul]), finSum_add]
      congr 1
      have hneg : ∀ {k : Nat} (f : Fin k → F), finSum (fun t => -(f t)) = -(finSum f) := by
        intro k f; induction k with
        | zero =>
          simp only [finSum]
          have h0 : (0 : F) + (-0) = 0 := add_neg 0
          rw [zero_add] at h0; exact h0.symm
        | succ k ih =>
          simp only [finSum, ih]
          have hsum : (finSum (fun i : Fin k => f i.castSucc) + f ⟨k, Nat.lt_succ_self k⟩)
                      + (-(finSum (fun i : Fin k => f i.castSucc)) + (-(f ⟨k, Nat.lt_succ_self k⟩))) = 0 := by
            rw [add_assoc, ← add_assoc (f ⟨k, Nat.lt_succ_self k⟩),
                add_comm (f ⟨k, Nat.lt_succ_self k⟩) (-(finSum (fun i : Fin k => f i.castSucc))),
                add_assoc, add_neg, add_zero, add_neg]
          have h2 := congrArg (fun x => (-(finSum (fun i : Fin k => f i.castSucc) + f ⟨k, Nat.lt_succ_self k⟩)) + x) hsum
          rw [← add_assoc,
              add_comm (-(finSum (fun i : Fin k => f i.castSucc) + f ⟨k, Nat.lt_succ_self k⟩)),
              add_neg, zero_add, add_zero] at h2
          exact h2
      exact hneg _
    rw [hSc]
    have hComb : ∀ (U V W : Mat F r d),
        frobInner (matSub U V) Δ + μ * frobInner W Δ
        = frobInner (matSub (matAdd U (matScale μ W)) V) Δ := by
      intro U V W
      simp only [frobInner, matSub, matAdd, matScale, sub_def]
      rw [finSum_mul_left, ← finSum_add]
      apply finSum_congr; intro i
      rw [finSum_mul_left, ← finSum_add]
      apply finSum_congr; intro j
      rw [← mul_assoc, ← right_distrib, add_assoc (U i j) (-(V i j)),
          add_comm (-(V i j)) (μ * W i j), ← add_assoc]
    rw [hComb]
    have hZero : matSub (matAdd (matMul Ap (matMul Xc (matTrans Xc)))
                                (matScale μ (matMul Ap (matMul Xg (matTrans Xg)))))
                        (matMul A (matMul Xc (matTrans Xc)))
                 = (fun _ _ => (0 : F)) := by
      rw [← matMul_scale_right, ← matMul_add_right, hNormal]
      funext i j; simp only [matSub, sub_def]; exact add_neg _
    rw [hZero, frobInner_zero_left]
  have hShuffle : ∀ (uc vc ic ug vg ig : F),
      ic + μ * ig = 0 →
      ((uc + vc) + (ic + ic)) + μ * ((ug + vg) + (ig + ig))
        = (uc + μ * ug) + (vc + μ * vg) := by
    intro uc vc ic ug vg ig hC
    rw [left_distrib, left_distrib, left_distrib]
    have h2 : (ic + ic) + (μ * ig + μ * ig) = 0 := by
      rw [add_assoc ic ic, ← add_assoc ic (μ * ig), add_comm ic (μ * ig),
          add_assoc (μ * ig) ic, ← add_assoc ic (μ * ig), hC, zero_add]
    calc ((uc + vc) + (ic + ic)) + ((μ * ug + μ * vg) + (μ * ig + μ * ig))
        = ((uc + vc) + (μ * ug + μ * vg)) + ((ic + ic) + (μ * ig + μ * ig)) := by
            rw [add_assoc (uc + vc), ← add_assoc (ic + ic), add_comm (ic + ic) (μ * ug + μ * vg),
                add_assoc (μ * ug + μ * vg), ← add_assoc (uc + vc)]
      _ = ((uc + vc) + (μ * ug + μ * vg)) + 0 := by rw [h2]
      _ = (uc + vc) + (μ * ug + μ * vg) := add_zero _
      _ = (uc + μ * ug) + (vc + μ * vg) := by
            rw [add_assoc, ← add_assoc vc (μ * ug), add_comm vc (μ * ug), add_assoc, ← add_assoc]
  exact hShuffle _ _ _ _ _ _ hCross

theorem fc_variational_optimal {r d nc ng : Nat}
    (A Ap Δ : Mat F r d) (Xc : Mat F d nc) (Xg : Mat F d ng) (μ : F)
    (hμ : 0 ≤ μ)
    (hNormal : matMul Ap (matAdd (matMul Xc (matTrans Xc)) (matScale μ (matMul Xg (matTrans Xg))))
               = matMul A (matMul Xc (matTrans Xc))) :
    fcObjective A Xc Xg μ Ap ≤ fcObjective A Xc Xg μ (matAdd Ap Δ) := by
  rw [fc_variational_identity A Ap Δ Xc Xg μ hNormal]
  apply le_add_of_nonneg_right
  have h1 := frobSq_nonneg (matMul Δ Xc)
  have h2 := mul_nonneg μ (frobSq (matMul Δ Xg)) hμ (frobSq_nonneg _)
  have h3 := add_le_add h1 h2
  rw [add_zero] at h3
  exact h3

/-!
### Explicit Ridge-Regularized Objective (`+ ε ‖A' - A‖_F²`) and Corollary 1 (`B` Untouched)
-/

def fcObjectiveRidge {r d nc ng : Nat}
    (A : Mat F r d) (Xc : Mat F d nc) (Xg : Mat F d ng) (ε μ : F) (Ap : Mat F r d) : F :=
  (frobSq (matMul (matSub Ap A) Xc) + ε * frobSq (matSub Ap A)) + μ * frobSq (matMul Ap Xg)

theorem fc_variational_identity_ridge {r d nc ng : Nat}
    (A Ap Δ : Mat F r d) (Xc : Mat F d nc) (Xg : Mat F d ng) (ε μ : F)
    (hNormal : matMul Ap (matAdd (matAdd (matMul Xc (matTrans Xc)) (matScale ε (matId d)))
                                 (matScale μ (matMul Xg (matTrans Xg))))
               = matMul A (matAdd (matMul Xc (matTrans Xc)) (matScale ε (matId d)))) :
    fcObjectiveRidge A Xc Xg ε μ (matAdd Ap Δ)
      = fcObjectiveRidge A Xc Xg ε μ Ap
        + ((frobSq (matMul Δ Xc) + ε * frobSq Δ) + μ * frobSq (matMul Δ Xg)) := by
  unfold fcObjectiveRidge
  have hSub : matSub (matAdd Ap Δ) A = matAdd (matSub Ap A) Δ := by
    funext i j; simp only [matSub, matAdd, sub_def]
    rw [add_comm (Ap i j) (Δ i j), add_assoc, add_comm (Δ i j) (Ap i j + (-(A i j)))]
  rw [hSub, matMul_add_left, matMul_add_left, frobSq_add, frobSq_add, frobSq_add]
  have hCross : (frobInner (matMul (matSub Ap A) Xc) (matMul Δ Xc)
                 + ε * frobInner (matSub Ap A) Δ)
                + μ * frobInner (matMul Ap Xg) (matMul Δ Xg) = 0 := by
    rw [frobInner_matMul_right, frobInner_matMul_right]
    have hMatSubMul : ∀ {k : Nat} (U V : Mat F r d) (M : Mat F d k),
        matMul (matSub U V) M = matSub (matMul U M) (matMul V M) := by
      intro k U V M
      funext i j; simp only [matMul, matSub, sub_def]
      rw [finSum_congr (fun t => by rw [right_distrib, neg_mul]), finSum_add]
      congr 1
      have hneg : ∀ {n : Nat} (f : Fin n → F), finSum (fun t => -(f t)) = -(finSum f) := by
        intro n f; induction n with
        | zero =>
          simp only [finSum]
          have h0 : (0 : F) + (-0) = 0 := add_neg 0
          rw [zero_add] at h0; exact h0.symm
        | succ n ih =>
          simp only [finSum, ih]
          have hsum : (finSum (fun i : Fin n => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩)
                      + (-(finSum (fun i : Fin n => f i.castSucc)) + (-(f ⟨n, Nat.lt_succ_self n⟩))) = 0 := by
            rw [add_assoc, ← add_assoc (f ⟨n, Nat.lt_succ_self n⟩),
                add_comm (f ⟨n, Nat.lt_succ_self n⟩) (-(finSum (fun i : Fin n => f i.castSucc))),
                add_assoc, add_neg, add_zero, add_neg]
          have h2 := congrArg (fun x => (-(finSum (fun i : Fin n => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩)) + x) hsum
          rw [← add_assoc,
              add_comm (-(finSum (fun i : Fin n => f i.castSucc) + f ⟨n, Nat.lt_succ_self n⟩)),
              add_neg, zero_add, add_zero] at h2
          exact h2
      exact hneg _
    rw [hMatSubMul]
    have hIdSub : matSub Ap A = matSub (matMul Ap (matId d)) (matMul A (matId d)) := by
      rw [matMul_id_right, matMul_id_right]
    rw [hIdSub]
    have hComb3 : ∀ (U1 V1 U2 V2 W : Mat F r d),
        (frobInner (matSub U1 V1) Δ + ε * frobInner (matSub U2 V2) Δ) + μ * frobInner W Δ
        = frobInner (matSub (matAdd (matAdd U1 (matScale ε U2)) (matScale μ W))
                            (matAdd V1 (matScale ε V2))) Δ := by
      intro U1 V1 U2 V2 W
      simp only [frobInner, matSub, matAdd, matScale, sub_def]
      rw [finSum_mul_left, ← finSum_add, finSum_mul_left, ← finSum_add]
      apply finSum_congr; intro i
      rw [finSum_mul_left, ← finSum_add, finSum_mul_left, ← finSum_add]
      apply finSum_congr; intro j
      rw [← mul_assoc, ← mul_assoc, ← right_distrib, ← right_distrib]
      congr 1
      have hNegAdd : ∀ (a b : F), -(a + b) = (-a) + (-b) := by
        intro a b
        have hsum : (a + b) + ((-a) + (-b)) = 0 := by
          rw [add_assoc, ← add_assoc b (-a), add_comm b (-a), add_assoc, add_neg, add_zero, add_neg]
        have h2 := congrArg (fun x => (-(a + b)) + x) hsum
        rw [← add_assoc, add_comm (-(a + b)), add_neg, zero_add, add_zero] at h2
        exact h2.symm
      rw [hNegAdd, left_distrib, mul_neg]
      calc ((U1 i j + -(V1 i j)) + (ε * U2 i j + -(ε * V2 i j))) + μ * W i j
          = ((U1 i j + ε * U2 i j) + (-(V1 i j) + -(ε * V2 i j))) + μ * W i j := by
              congr 1
              rw [add_assoc (U1 i j), ← add_assoc (-(V1 i j)), add_comm (-(V1 i j)) (ε * U2 i j),
                  add_assoc (ε * U2 i j), ← add_assoc (U1 i j)]
        _ = ((U1 i j + ε * U2 i j) + μ * W i j) + (-(V1 i j) + -(ε * V2 i j)) := by
              rw [add_assoc (U1 i j + ε * U2 i j), add_comm (-(V1 i j) + -(ε * V2 i j)) (μ * W i j),
                  ← add_assoc]
    rw [hComb3]
    have hZero : matSub
        (matAdd (matAdd (matMul Ap (matMul Xc (matTrans Xc))) (matScale ε (matMul Ap (matId d))))
                (matScale μ (matMul Ap (matMul Xg (matTrans Xg)))))
        (matAdd (matMul A (matMul Xc (matTrans Xc))) (matScale ε (matMul A (matId d))))
        = (fun _ _ => (0 : F)) := by
      rw [← matMul_scale_right ε Ap (matId d),
          ← matMul_scale_right μ Ap (matMul Xg (matTrans Xg)),
          ← matMul_scale_right ε A (matId d),
          ← matMul_add_right, ← matMul_add_right, ← matMul_add_right, hNormal]
      funext i j; simp only [matSub, sub_def]; exact add_neg _
    rw [hZero, frobInner_zero_left]
  have hShuffle3 : ∀ (uc vc ic ur vr ir ug vg ig : F),
      (ic + ε * ir) + μ * ig = 0 →
      (((uc + vc) + (ic + ic)) + ε * ((ur + vr) + (ir + ir))) + μ * ((ug + vg) + (ig + ig))
        = ((uc + ε * ur) + μ * ug) + ((vc + ε * vr) + μ * vg) := by
    intro uc vc ic ur vr ir ug vg ig hC
    rw [left_distrib, left_distrib, left_distrib, left_distrib, left_distrib, left_distrib]
    have hPair : ∀ (a b c d : F), (a + b) + (c + d) = (a + c) + (b + d) := by
      intro a b c d
      rw [add_assoc a b, ← add_assoc b c, add_comm b c, add_assoc c b, ← add_assoc a c]
    have hDouble : ((ic + ic) + (ε * ir + ε * ir)) + (μ * ig + μ * ig) = 0 := by
      rw [hPair ic ic (ε * ir) (ε * ir),
          hPair (ic + ε * ir) (ic + ε * ir) (μ * ig) (μ * ig), hC, add_zero]
    rw [hPair (uc + vc) (ic + ic) (ε * ur + ε * vr) (ε * ir + ε * ir),
        hPair ((uc + vc) + (ε * ur + ε * vr)) ((ic + ic) + (ε * ir + ε * ir))
              (μ * ug + μ * vg) (μ * ig + μ * ig),
        hDouble, add_zero,
        hPair uc vc (ε * ur) (ε * vr),
        hPair (uc + ε * ur) (vc + ε * vr) (μ * ug) (μ * vg)]
  exact hShuffle3 _ _ _ _ _ _ _ _ _ hCross

theorem fc_variational_optimal_ridge {r d nc ng : Nat}
    (A Ap Δ : Mat F r d) (Xc : Mat F d nc) (Xg : Mat F d ng) (ε μ : F)
    (hε : 0 ≤ ε) (hμ : 0 ≤ μ)
    (hNormal : matMul Ap (matAdd (matAdd (matMul Xc (matTrans Xc)) (matScale ε (matId d)))
                                 (matScale μ (matMul Xg (matTrans Xg))))
               = matMul A (matAdd (matMul Xc (matTrans Xc)) (matScale ε (matId d)))) :
    fcObjectiveRidge A Xc Xg ε μ Ap ≤ fcObjectiveRidge A Xc Xg ε μ (matAdd Ap Δ) := by
  rw [fc_variational_identity_ridge A Ap Δ Xc Xg ε μ hNormal]
  apply le_add_of_nonneg_right
  have h1 := frobSq_nonneg (matMul Δ Xc)
  have h2 := mul_nonneg ε (frobSq Δ) hε (frobSq_nonneg _)
  have h12 := add_le_add h1 h2
  rw [add_zero] at h12
  have h3 := mul_nonneg μ (frobSq (matMul Δ Xg)) hμ (frobSq_nonneg _)
  have h123 := add_le_add h12 h3
  rw [add_zero] at h123
  exact h123

/-- Corollary 1: Leaving `B` untouched is globally optimal for the full LoRA layer over all `Mat F m d`. -/
theorem corollary_b_untouched {m r d nc ng : Nat}
    (B : Mat F m r) (s : F) (A Ap : Mat F r d) (Δ : Mat F m d)
    (Xc : Mat F d nc) (Xg : Mat F d ng) (ε μ : F)
    (hε : 0 ≤ ε) (hμ : 0 ≤ μ)
    (hNormal : matMul Ap (matAdd (matAdd (matMul Xc (matTrans Xc)) (matScale ε (matId d)))
                                 (matScale μ (matMul Xg (matTrans Xg))))
               = matMul A (matAdd (matMul Xc (matTrans Xc)) (matScale ε (matId d)))) :
    fcObjectiveRidge (matMul (matScale s B) A) Xc Xg ε μ (matMul (matScale s B) Ap)
      ≤ fcObjectiveRidge (matMul (matScale s B) A) Xc Xg ε μ (matAdd (matMul (matScale s B) Ap) Δ) := by
  have hNormalFull :
      matMul (matMul (matScale s B) Ap)
             (matAdd (matAdd (matMul Xc (matTrans Xc)) (matScale ε (matId d)))
                     (matScale μ (matMul Xg (matTrans Xg))))
      = matMul (matMul (matScale s B) A)
               (matAdd (matMul Xc (matTrans Xc)) (matScale ε (matId d))) := by
    rw [matMul_assoc, hNormal, ← matMul_assoc]
  exact fc_variational_optimal_ridge (matMul (matScale s B) A) (matMul (matScale s B) Ap) Δ
    Xc Xg ε μ hε hμ hNormalFull

/-!
## Theorems 2 & 3: Generalized Rayleigh Gate Equivalence & Identity at μ = 0 (Proposition 1, Part 2)
-/

def rayleighGate {d : Nat} (Cp V : Mat F d d) (γ : Fin d → F) (μ : F) : Mat F d d :=
  matMul (matMul (matMul Cp V) (matDiag (fun i => γ i / (γ i + μ)))) (matTrans V)

theorem rayleigh_gate_eq_fc {d : Nat}
    (Ct Cp V Vinv : Mat F d d) (γ : Fin d → F) (μ : F)
    (hV_right : matMul V Vinv = matId d)
    (hCp : matMul (matTrans V) (matMul Cp V) = matId d)
    (hCt : matMul (matTrans V) (matMul Ct V) = matDiag γ)
    (hDen : ∀ i, γ i + μ ≠ 0) :
    matMul (rayleighGate Cp V γ μ) (matAdd Ct (matScale μ Cp)) = Ct := by
  unfold rayleighGate
  have hVt_inv : matMul (matTrans Vinv) (matTrans V) = matId d := by
    funext i j; simp only [matMul, matTrans, matId]
    have h := congrFun (congrFun hV_right j) i
    simp only [matMul, matId] at h
    rw [finSum_congr (fun t => mul_comm (Vinv t i) (V j t)), h]
    by_cases hij : i = j
    · subst hij; simp only [ite_true]
    · simp only [hij, Ne.symm hij, ite_false]
  have hCpVVt : matMul (matMul Cp V) (matTrans V) = matId d := by
    have h1 := congrArg (fun M => matMul (matMul (matTrans Vinv) M) (matTrans V)) hCp
    rw [matMul_id_right, hVt_inv, ← matMul_assoc (matTrans Vinv), hVt_inv, matMul_id_left] at h1
    exact h1
  have hRightV : matMul (matMul (matMul (matMul (matMul Cp V) (matDiag (fun i => γ i / (γ i + μ)))) (matTrans V))
                                (matAdd Ct (matScale μ Cp))) V
                 = matMul Ct V := by
    rw [matMul_assoc, matMul_assoc (matMul (matMul Cp V) _)]
    have hMid : matMul (matTrans V) (matMul (matAdd Ct (matScale μ Cp)) V)
                = matDiag (fun i => γ i + μ) := by
      rw [matMul_add_left, matMul_add_right, hCt]
      have hSc : matMul (matTrans V) (matMul (matScale μ Cp) V) = matScale μ (matId d) := by
        have h1 : matMul (matScale μ Cp) V = matScale μ (matMul Cp V) := by
          funext i j; simp only [matMul, matScale, finSum_mul_left]
          exact finSum_congr (fun t => mul_assoc _ _ _)
        rw [h1, matMul_scale_right, hCp]
      rw [hSc]
      funext i j; simp only [matAdd, matDiag, matScale, matId]
      by_cases hij : i = j
      · subst hij; simp only [ite_true, mul_one]
      · simp only [hij, ite_false, mul_zero, add_zero]
    rw [← matMul_assoc (matTrans V), matMul_assoc (matTrans V), hMid]
    rw [matMul_assoc (matMul Cp V), matDiag_mul_diag]
    have hCancel : (fun i => (γ i / (γ i + μ)) * (γ i + μ)) = γ := by
      funext i; rw [div_def, mul_assoc, inv_mul (γ i + μ) (hDen i), mul_one]
    rw [hCancel, ← hCt, ← matMul_assoc (matMul Cp V), hCpVVt, matMul_id_left]
  have hFin := congrArg (fun M => matMul M Vinv) hRightV
  rw [matMul_assoc _ V Vinv, hV_right, matMul_id_right,
      matMul_assoc Ct V Vinv, hV_right, matMul_id_right] at hFin
  exact hFin

theorem rayleigh_gate_zero_eq_id {d : Nat}
    (Cp V Vinv : Mat F d d) (γ : Fin d → F)
    (hV_right : matMul V Vinv = matId d)
    (hCp : matMul (matTrans V) (matMul Cp V) = matId d)
    (hγ : ∀ i, γ i ≠ 0) :
    rayleighGate Cp V γ 0 = matId d := by
  unfold rayleighGate
  have hDiag : matDiag (fun i => γ i / (γ i + 0)) = matId d := by
    funext i j; simp only [matDiag, matId, div_def, add_zero]
    by_cases hij : i = j
    · subst hij; simp only [ite_true]; exact mul_inv (γ i) (hγ i)
    · simp only [hij, ite_false]
  rw [hDiag, matMul_id_right]
  have hVt_inv : matMul (matTrans Vinv) (matTrans V) = matId d := by
    funext i j; simp only [matMul, matTrans, matId]
    have h := congrFun (congrFun hV_right j) i
    simp only [matMul, matId] at h
    rw [finSum_congr (fun t => mul_comm (Vinv t i) (V j t)), h]
    by_cases hij : i = j
    · subst hij; simp only [ite_true]
    · simp only [hij, Ne.symm hij, ite_false]
  have h1 := congrArg (fun M => matMul (matMul (matTrans Vinv) M) (matTrans V)) hCp
  rw [matMul_id_right, hVt_inv, ← matMul_assoc (matTrans Vinv), hVt_inv, matMul_id_left] at h1
  exact h1

/-!
## Theorem 4: Strict Contraction & Monotonicity of Forgetting Risk (Proposition 1, Part 2)
-/

theorem gate_factor_bounds (γ μ : F) (hγ : 0 ≤ γ) (hμ : 0 ≤ μ) (hpos : γ + μ ≠ 0) :
    0 ≤ γ / (γ + μ) ∧ γ / (γ + μ) ≤ 1 := by
  have hsum_nn : 0 ≤ γ + μ := by
    have h := add_le_add hγ hμ; rw [add_zero] at h; exact h
  have hinv_nn : 0 ≤ OrderedField.inv (γ + μ) := inv_pos (γ + μ) hsum_nn hpos
  constructor
  · rw [div_def]; exact mul_nonneg γ (OrderedField.inv (γ + μ)) hγ hinv_nn
  · have hle : γ ≤ γ + μ := le_add_of_nonneg_right γ μ hμ
    have hmul := mul_le_mul_of_nonneg_right hle hinv_nn
    rw [mul_inv (γ + μ) hpos] at hmul
    exact hmul

theorem gate_factor_antitone (γ μ₁ μ₂ : F)
    (hγ : 0 ≤ γ) (hμ₁ : 0 ≤ μ₁) (hμ12 : μ₁ ≤ μ₂)
    (hp1 : γ + μ₁ ≠ 0) (hp2 : γ + μ₂ ≠ 0) :
    γ / (γ + μ₂) ≤ γ / (γ + μ₁) := by
  have hμ₂ : 0 ≤ μ₂ := le_trans hμ₁ hμ12
  have hs1 : 0 ≤ γ + μ₁ := by have h := add_le_add hγ hμ₁; rw [add_zero] at h; exact h
  have hs2 : 0 ≤ γ + μ₂ := by have h := add_le_add hγ hμ₂; rw [add_zero] at h; exact h
  have hi1 : 0 ≤ OrderedField.inv (γ + μ₁) := inv_pos _ hs1 hp1
  have hi2 : 0 ≤ OrderedField.inv (γ + μ₂) := inv_pos _ hs2 hp2
  have hle : γ + μ₁ ≤ γ + μ₂ := add_le_add_left μ₁ μ₂ γ hμ12
  have hinv_le : OrderedField.inv (γ + μ₂) ≤ OrderedField.inv (γ + μ₁) := by
    have h1 := mul_le_mul_of_nonneg_left hle hi2
    have h2 := mul_le_mul_of_nonneg_right h1 hi1
    rw [mul_assoc (OrderedField.inv (γ + μ₂)) (γ + μ₁) (OrderedField.inv (γ + μ₁)),
        mul_inv (γ + μ₁) hp1, mul_one,
        inv_mul (γ + μ₂) hp2, one_mul] at h2
    exact h2
  rw [div_def, div_def]
  exact mul_le_mul_of_nonneg_left hinv_le hγ

theorem mode_risk_contractive_and_monotone (γ μ₁ μ₂ a : F)
    (hγ : 0 ≤ γ) (hμ₁ : 0 ≤ μ₁) (hμ12 : μ₁ ≤ μ₂)
    (hp1 : γ + μ₁ ≠ 0) (hp2 : γ + μ₂ ≠ 0) :
    let s1 := γ / (γ + μ₁)
    let s2 := γ / (γ + μ₂)
    (s2 * s2) * (a * a) ≤ (s1 * s1) * (a * a) ∧ (s1 * s1) * (a * a) ≤ a * a := by
  intro s1 s2
  have hμ₂ : 0 ≤ μ₂ := le_trans hμ₁ hμ12
  have hb1 := gate_factor_bounds γ μ₁ hγ hμ₁ hp1
  have hb2 := gate_factor_bounds γ μ₂ hγ hμ₂ hp2
  have hant := gate_factor_antitone γ μ₁ μ₂ hγ hμ₁ hμ12 hp1 hp2
  have ha2 : 0 ≤ a * a := sq_nonneg a
  constructor
  · have hsq : s2 * s2 ≤ s1 * s1 :=
      le_trans (mul_le_mul_of_nonneg_left hant hb2.1) (mul_le_mul_of_nonneg_right hant hb1.1)
    exact mul_le_mul_of_nonneg_right hsq ha2
  · have hsq1 : s1 * s1 ≤ 1 := by
      have h := mul_le_mul_of_nonneg_left hb1.2 hb1.1
      rw [mul_one] at h
      exact le_trans h hb1.2
    have h := mul_le_mul_of_nonneg_right hsq1 ha2
    rw [one_mul] at h
    exact h

theorem total_forgetting_risk_monotone {d : Nat} (γ a : Fin d → F) (μ₁ μ₂ : F)
    (hγ : ∀ i, 0 ≤ γ i) (hμ₁ : 0 ≤ μ₁) (hμ12 : μ₁ ≤ μ₂)
    (hp1 : ∀ i, γ i + μ₁ ≠ 0) (hp2 : ∀ i, γ i + μ₂ ≠ 0) :
    finSum (fun i => ((γ i / (γ i + μ₂)) * (γ i / (γ i + μ₂))) * (a i * a i))
      ≤ finSum (fun i => ((γ i / (γ i + μ₁)) * (γ i / (γ i + μ₁))) * (a i * a i))
    ∧ finSum (fun i => ((γ i / (γ i + μ₁)) * (γ i / (γ i + μ₁))) * (a i * a i))
      ≤ finSum (fun i => a i * a i) := by
  constructor
  · exact finSum_le_finSum _ _ (fun i =>
      (mode_risk_contractive_and_monotone (γ i) μ₁ μ₂ (a i) (hγ i) hμ₁ hμ12 (hp1 i) (hp2 i)).1)
  · exact finSum_le_finSum _ _ (fun i =>
      (mode_risk_contractive_and_monotone (γ i) μ₁ μ₂ (a i) (hγ i) hμ₁ hμ12 (hp1 i) (hp2 i)).2)

end FieldLemmas
end FCProofs
