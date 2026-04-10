#=
Flowmap cat example: learning a one-step generative map via
Lagrangian Self-Distillation (LSD).

Reference: "How to build a consistency model: Learning flow maps
via self-distillation" (Boffi, Albergo & Vanden-Eijnden, NeurIPS 2025)

Instead of learning a velocity field b_t(x) and integrating an ODE,
we directly learn the flow map X_{s,t}(x) = x + (t-s)*v_{s,t}(x).
A single evaluation X_{0,1}(x_0) generates a sample in one step.

The training loss L_SD = L_b + L_D combines:
  L_b : standard flow-matching on the diagonal s = t
  L_D : Lagrangian self-distillation on the off-diagonal s < t

The LSD objective enforces the Lagrangian condition (Eq. 8):
  d_t X_{s,t}(x) = v_{t,t}(X_{s,t}(x))
by penalising |d_t X_hat - stopgrad(v_hat_{t,t}(X_hat))|^2.

The time derivative d_t X_hat requires a JVP through the network
w.r.t. its time input t, computed via Jester.jl.
=#

using Flux, RandomFeatureMaps, Optimisers, Jester, Zygote, Plots, Statistics, CUDA, JLD2, ProgressMeter

CUDA.device!(0)
dev = cu

# ── Cat shape (copied from Flowfusion.jl) ────────────────────────────────────

cat_shape(t) = [-(721*sin(t))/4+196/3*sin(2*t)-86/3*sin(3*t)-131/2*sin(4*t)+477/14*sin(5*t)+27*sin(6*t)-29/2*sin(7*t)+68/5*sin(8*t)+1/10*sin(9*t)+23/4*sin(10*t)-19/2*sin(12*t)-85/21*sin(13*t)+2/3*sin(14*t)+27/5*sin(15*t)+7/4*sin(16*t)+17/9*sin(17*t)-4*sin(18*t)-1/2*sin(19*t)+1/6*sin(20*t)+6/7*sin(21*t)-1/8*sin(22*t)+1/3*sin(23*t)+3/2*sin(24*t)+13/5*sin(25*t)+sin(26*t)-2*sin(27*t)+3/5*sin(28*t)-1/5*sin(29*t)+1/5*sin(30*t)+(2337*cos(t))/8-43/5*cos(2*t)+322/5*cos(3*t)-117/5*cos(4*t)-26/5*cos(5*t)-23/3*cos(6*t)+143/4*cos(7*t)-11/4*cos(8*t)-31/3*cos(9*t)-13/4*cos(10*t)-9/2*cos(11*t)+41/20*cos(12*t)+8*cos(13*t)+2/3*cos(14*t)+6*cos(15*t)+17/4*cos(16*t)-3/2*cos(17*t)-29/10*cos(18*t)+11/6*cos(19*t)+12/5*cos(20*t)+3/2*cos(21*t)+11/12*cos(22*t)-4/5*cos(23*t)+cos(24*t)+17/8*cos(25*t)-7/2*cos(26*t)-5/6*cos(27*t)-11/10*cos(28*t)+1/2*cos(29*t)-1/5*cos(30*t),
    -(637*sin(t))/2-188/5*sin(2*t)-11/7*sin(3*t)-12/5*sin(4*t)+11/3*sin(5*t)-37/4*sin(6*t)+8/3*sin(7*t)+65/6*sin(8*t)-32/5*sin(9*t)-41/4*sin(10*t)-38/3*sin(11*t)-47/8*sin(12*t)+5/4*sin(13*t)-41/7*sin(14*t)-7/3*sin(15*t)-13/7*sin(16*t)+17/4*sin(17*t)-9/4*sin(18*t)+8/9*sin(19*t)+3/5*sin(20*t)-2/5*sin(21*t)+4/3*sin(22*t)+1/3*sin(23*t)+3/5*sin(24*t)-3/5*sin(25*t)+6/5*sin(26*t)-1/5*sin(27*t)+10/9*sin(28*t)+1/3*sin(29*t)-3/4*sin(30*t)-(125*cos(t))/2-521/9*cos(2*t)-359/3*cos(3*t)+47/3*cos(4*t)-33/2*cos(5*t)-5/4*cos(6*t)+31/8*cos(7*t)+9/10*cos(8*t)-119/4*cos(9*t)-17/2*cos(10*t)+22/3*cos(11*t)+15/4*cos(12*t)-5/2*cos(13*t)+19/6*cos(14*t)+7/4*cos(15*t)+31/4*cos(16*t)-cos(17*t)+11/10*cos(18*t)-2/3*cos(19*t)+13/3*cos(20*t)-5/4*cos(21*t)+2/3*cos(22*t)+1/4*cos(23*t)+5/6*cos(24*t)+3/4*cos(26*t)-1/2*cos(27*t)-1/10*cos(28*t)-1/3*cos(29*t)-1/19*cos(30*t)]

random_literal_cat(dims...; sigma = 0.05f0) =
    typeof(sigma).(stack([cat_shape(rand()*2pi)/200 for _ in zeros(dims...)]) .+ randn(2, dims...) * sigma)

# ── Model: v_hat_{s,t}(x)  ──────────────────────────────────────────────────
# The flow map is X_hat_{s,t}(x) = x + (t - s) * v_hat_{s,t}(x).
# On the diagonal s = t, v_{t,t}(x) recovers the velocity field b_t(x).

struct FMapModel{A}
    layers::A
end
Flux.@layer FMapModel

function FMapModel(; embeddim = 256, spacedim = 2, nlayers = 3)
    embed_s     = Chain(RandomFourierFeatures(1 => embeddim, 1f0), Dense(embeddim => embeddim, swish))
    embed_t     = Chain(RandomFourierFeatures(1 => embeddim, 1f0), Dense(embeddim => embeddim, swish))
    embed_state = Chain(RandomFourierFeatures(spacedim => embeddim, 1f0), Dense(embeddim => embeddim, swish))
    ffs         = [Dense(embeddim => embeddim, swish) for _ in 1:nlayers]
    decode      = Dense(embeddim => spacedim)
    FMapModel((; embed_s, embed_t, embed_state, ffs, decode))
end

function (f::FMapModel)(s, t, x)
    l = f.layers
    sv = reshape(s, 1, :)
    tv = reshape(t, 1, :)
    h = l.embed_s(sv) .+ l.embed_t(tv) .+ l.embed_state(x)
    for ff in l.ffs
        h = h .+ ff(h)
    end
    l.decode(h)
end

# ── Sampling distributions ───────────────────────────────────────────────────

T = Float32
sampleX0(n) = randn(T, 2, n)
sampleX1(n) = random_literal_cat(n, sigma = T(0.05))

# ── Multi-step inference (CPU, for plotting) ─────────────────────────────────

function flowmap_gen(m, x0, steps)
    x = copy(x0)
    n = size(x0, 2)
    trajectory = [(s = T(0), x = copy(x0))]
    for (si, ti) in zip(steps[1:end-1], steps[2:end])
        sv = fill(T(si), n)
        tv = fill(T(ti), n)
        v  = m(sv, tv, x)
        x  = x .+ T(ti - si) .* v
        push!(trajectory, (s = T(ti), x = copy(x)))
    end
    x, trajectory
end

# ── Training ─────────────────────────────────────────────────────────────────

checkpoint = "flowmap_cat_weights.jld2"

model = FMapModel(embeddim = 256, nlayers = 3, spacedim = 2) |> dev
θ, re = Flux.destructure(model)

if isfile(checkpoint)
    println("Loading weights from $checkpoint")
    θ, losses = jldopen(checkpoint) do f
        f["theta"] |> dev, T.(f["losses"])
    end
else
    println("No checkpoint found, training from scratch...")
    opt = Optimisers.setup(AdamW(eta = 1f-3), θ)

    M     = 512          # total batch size
    η     = 0.75f0       # fraction placed on the diagonal s = t
    iters = 20000
    losses = Vector{T}(undef, iters)
    prog = Progress(iters; showspeed=true)

    for i in 1:iters
        M_d = round(Int, η * M)
        M_o = M - M_d

        # ── Diagonal samples (flow matching) ─────────────────────────────────
        x0_d = sampleX0(M_d) |> dev;  x1_d = sampleX1(M_d) |> dev
        t_d  = CUDA.rand(T, M_d) .* 0.999f0
        td   = reshape(t_d, 1, :)
        It   = (1f0 .- td) .* x0_d .+ td .* x1_d
        Idot = x1_d .- x0_d

        # ── Off-diagonal samples (LSD distillation) ─────────────────────────
        x0_o = sampleX0(M_o) |> dev;  x1_o = sampleX1(M_o) |> dev
        t_o  = CUDA.rand(T, M_o) .* 0.999f0
        s_o  = CUDA.rand(T, M_o) .* t_o
        so   = reshape(s_o, 1, :)
        Is   = (1f0 .- so) .* x0_o .+ so .* x1_o
        Δt   = reshape(t_o .- s_o, 1, :)

        # ── Teacher target (stopgrad) ────────────────────────────────────────
        m_cur    = re(θ)
        v_st_sg  = m_cur(s_o, t_o, Is)
        Xhat_sg  = Is .+ Δt .* v_st_sg
        teacher  = m_cur(t_o, t_o, Xhat_sg)

        # Pre-allocate JVP direction on GPU (ones for d/dt)
        jvp_dir = CUDA.ones(T, M_o)

        # Loss scaling: upweight predictions near t = 1 (close to data)
        # Same as Flowfusion's scalefloss: 1 / (1.05 - t)^2
        c_d = reshape(1f0 ./ (1.05f0 .- t_d) .^ 2, 1, :)
        c_o = reshape(1f0 ./ (1.05f0 .- t_o) .^ 2, 1, :)

        # ── Gradient step ────────────────────────────────────────────────────
        l, g = Flux.withgradient(θ) do θ_
            # Diagonal loss  L_b = E[ c(t) * |v_hat_{t,t}(I_t) - I_dot_t|^2 ]
            v_diag = re(θ_)(t_d, t_d, It)
            L_b    = mean(sum((v_diag .- Idot) .^ 2, dims = 1) .* c_d)

            # LSD loss  L_D = E[ c(t) * |d_t X_hat_{s,t}(I_s) - teacher|^2 ]
            # d_t X_hat = v_hat + (t - s) * d_t v_hat   via JVP w.r.t. t
            f_jvp(t_in, θ__) = re(θ__)(s_o, t_in, Is)
            v_st, dv_dt = jvp(f_jvp, t_o, θ_, jvp_dir)
            dt_Xhat = v_st .+ Δt .* dv_dt

            L_D = mean(sum((dt_Xhat .- teacher) .^ 2, dims = 1) .* c_o)

            L_b + L_D
        end

        global opt, θ = Optimisers.update!(opt, θ, g[1])
        losses[i] = l
        next!(prog; showvalues=[(:loss, round(l, digits=4))])
    end

    # Save weights to checkpoint
    jldsave(checkpoint; theta = cpu(θ), losses = losses)
    println("Saved weights to $checkpoint")
end

# ── Plot 0: training loss ────────────────────────────────────────────────────

if !isempty(losses)
    w = max(1, length(losses) ÷ 200)
    smoothed = [mean(losses[max(1,i-w+1):i]) for i in 1:length(losses)]
    p0 = plot(smoothed, xlabel = "Iteration", ylabel = "Loss", title = "Training loss",
        label = "smoothed", lw = 2, color = :blue, yscale = :log10, legend = :topright)
    display(p0)
    savefig(p0, "flowmap_cat_loss.png")
end

# ── Inference & plotting (pull to CPU) ───────────────────────────────────────

m_cpu = re(θ) |> cpu
n_samples = 5000

X1_true = sampleX1(n_samples)

x0 = sampleX0(n_samples)
v01 = m_cpu(zeros(T, n_samples), ones(T, n_samples), x0)
X1_onestep = x0 .+ v01

x0_multi = copy(x0)
steps = T.(0.0:0.05:1.0)
X1_multi, traj = flowmap_gen(m_cpu, x0_multi, steps)

# ── Plot 1: one-step vs true ─────────────────────────────────────────────────

p1 = scatter(x0[1,:], x0[2,:], msw = 0, ms = 1, color = :blue, alpha = 0.3,
    label = "X0 (noise)", size = (500, 500), title = "Flowmap cat — 1 step",
    aspect_ratio = :equal, legend = :topleft)
scatter!(X1_true[1,:], X1_true[2,:], msw = 0, ms = 1, color = :orange, alpha = 0.4, label = "X1 (true)")
scatter!(X1_onestep[1,:], X1_onestep[2,:], msw = 0, ms = 1, color = :green, alpha = 0.4, label = "X1 (1-step)")
display(p1)
savefig(p1, "flowmap_cat_1step.png")

# ── Plot 2: multi-step with trajectories ─────────────────────────────────────

p2 = scatter(x0[1,:], x0[2,:], msw = 0, ms = 1, color = :blue, alpha = 0.2,
    label = "X0", size = (500, 500), title = "Flowmap cat — $(length(steps)-1) steps",
    aspect_ratio = :equal, legend = :topleft)
for j in 1:40:n_samples
    xs = [traj[k].x[1, j] for k in 1:length(traj)]
    ys = [traj[k].x[2, j] for k in 1:length(traj)]
    plot!(xs, ys, color = :red, alpha = 0.3, label = j == 1 ? "trajectories" : :none)
end
scatter!(X1_true[1,:], X1_true[2,:], msw = 0, ms = 1, color = :orange, alpha = 0.4, label = "X1 (true)")
scatter!(X1_multi[1,:], X1_multi[2,:], msw = 0, ms = 1, color = :green, alpha = 0.4, label = "X1 (multi-step)")
display(p2)
savefig(p2, "flowmap_cat_multistep.png")

# ── Plot 3: intermediate states for 4-step generation ───────────────────────

N_steps = 2
grid4 = T.(range(0, 1, length = N_steps + 1))
_, traj4 = flowmap_gen(m_cpu, copy(x0), grid4)

p3 = plot(layout = (1, N_steps + 1), size = (400 * (N_steps + 1), 400))
for (idx, snap) in enumerate(traj4)
    scatter!(p3[idx], snap.x[1,:], snap.x[2,:], msw = 0, ms = 1,
        color = :green, alpha = 0.4, label = :none, aspect_ratio = :equal,
        title = idx == 1 ? "t = 0 (noise)" : "step $((idx-1))  t = $(round(snap.s, digits=2))")
    scatter!(p3[idx], X1_true[1,:], X1_true[2,:], msw = 0, ms = 1,
        color = :orange, alpha = 0.15, label = :none)
end
display(p3)
savefig(p3, "flowmap_cat_steps_comparison.png")

println("Done! Saved: flowmap_cat_loss.png, flowmap_cat_1step.png, flowmap_cat_multistep.png, flowmap_cat_steps_comparison.png")
