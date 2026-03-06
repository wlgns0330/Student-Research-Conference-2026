include("../../Julia-Rootfinding/src/CombinedSolver.jl")
using LinearAlgebra, Plots, Statistics


beginning = time()

# download camera and pictures data and load it
include(download("https://gist.githubusercontent.com/PBrdng/46436855f3755c5a959a7c5d6ba7e32b/raw/5e6be8f4c9673f0dd26010b5e0cefc8e953fc1c0/cameras.jl"))
include(download("https://gist.githubusercontent.com/PBrdng/46436855f3755c5a959a7c5d6ba7e32b/raw/5e6be8f4c9673f0dd26010b5e0cefc8e953fc1c0/pictures.jl"))

n₁, n₂ = 1, 2

function preprocess_photos(ps, n₁::Int, n₂::Int; N::Int=4983, scale::Real=648)
    cols = (2n₁-1, 2n₁, 2n₂-1, 2n₂)
    photos = [ps[i, collect(cols)] for i in 1:N]
    filter!(pᵢ -> all(pᵢ .> 0), photos)       # drop missing (-1)
    map!(pᵢ -> pᵢ ./ scale, photos, photos)   # normalize
    return photos
end

photos = preprocess_photos(ps, n₁, n₂)

# Camera blocks
M1 = cams[1][1:2, :]   # 2x4
m1 = cams[1][3, :]     # 1x4 (acts like length-4 vector)
M2 = cams[2][1:2, :]
m2 = cams[2][3, :]

# ---- objective value (for picking best) ----
function original(x1, x2, x3, P)
    p = reshape(P, 2, 2)
    x = [x1, x2, x3, 1.0]

    y1 = M1 * x
    z1 = dot(m1, x)
    r1 = y1 / z1 - p[:, 1]

    y2 = M2 * x
    z2 = dot(m2, x)
    r2 = y2 / z2 - p[:, 2]

    return dot(r1, r1) + dot(r2, r2)
end

function pick_best(solutions, P)
    isempty(solutions) && return nothing
    vals = map(solutions) do r
        original(r[1], r[2], r[3], P)
    end
    _, idx = findmin(vals)
    s = solutions[idx]
    return (s[1], s[2], s[3])
end

# ---- gradient equations for F(x)=||y1/z1-p1||^2 + ||y2/z2-p2||^2 ----
function create_grad(P)
    p = reshape(P, 2, 2)

    # k = 1,2,3 for x1,x2,x3 component
    function grad_component(k, x1, x2, x3)
        x = [x1, x2, x3, 1.0]

        # camera 1
        y1 = M1 * x
        z1 = dot(m1, x)
        r1 = y1 / z1 - p[:, 1]
        J1col = (z1 * M1[:, k] - m1[k] * y1) / (z1^2)

        # camera 2
        y2 = M2 * x
        z2 = dot(m2, x)
        r2 = y2 / z2 - p[:, 2]
        J2col = (z2 * M2[:, k] - m2[k] * y2) / (z2^2)

        return 2.0 * (dot(J1col, r1) + dot(J2col, r2))
    end

    eq1(x1, x2, x3) = grad_component(1, x1, x2, x3)
    eq2(x1, x2, x3) = grad_component(2, x1, x2, x3)
    eq3(x1, x2, x3) = grad_component(3, x1, x2, x3)

    return [eq1, eq2, eq3]
end

reconstructed_points = Vector{NTuple{3,Float64}}()
empty_count = 0

for (k, P) in enumerate(photos)
    start = time()
    eqs = create_grad(P)
    println("Time to create equations $(time() - start)")

    start = time()
    solutions = solve(eqs, -ones(3), ones(3))
    println("Time to solve equations $(time() - start)")

    rp = pick_best(solutions, P)
    if rp === nothing
        empty_count += 1
    else
        push!(reconstructed_points, rp)
    end

    if k % 25 == 0
        println("Processed $k / $(length(photos))")
    end
end

println("Reconstructed points: $(length(reconstructed_points))")
println("Empty solves:         $empty_count")
println("Total time:           $(time() - beginning) seconds")

# -----------------------------
# Plot + save
# -----------------------------
gr()

X = reduce(vcat, (reshape(collect(r), 1, 3) for r in reconstructed_points))
μ  = vec(mean(X, dims=1))
Xc = X .- μ'
Xc ./= maximum(norm.(eachrow(Xc)))

plt = scatter(
    Xc[:,1], Xc[:,2], Xc[:,3],
    markersize=2, legend=false,
    aspect_ratio=:equal,
    xlabel="X", ylabel="Y", zlabel="Z",
    title="Reconstructed points (normalized 3-var)"
)

display(plt)
savefig(plt, "hand_grad2.png")
println("Saved plot: points_vision3_normalized.png")

