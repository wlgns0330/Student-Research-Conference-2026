include("../../Julia-Rootfinding/src/CombinedSolver.jl")
using LinearAlgebra, Plots, Statistics


beginning = time()

# download camera and pictures data and load it
include(download("https://gist.githubusercontent.com/PBrdng/46436855f3755c5a959a7c5d6ba7e32b/raw/5e6be8f4c9673f0dd26010b5e0cefc8e953fc1c0/cameras.jl"))
include(download("https://gist.githubusercontent.com/PBrdng/46436855f3755c5a959a7c5d6ba7e32b/raw/5e6be8f4c9673f0dd26010b5e0cefc8e953fc1c0/pictures.jl"))
n₁, n₂ = 1, 2
camera_numbers = [n₁, n₂]

function preprocess_photos(ps, n₁::Int, n₂::Int; N::Int=4983, scale::Real=648)
    cols = (2n₁-1, 2n₁, 2n₂-1, 2n₂)
    photos = [ps[i, collect(cols)] for i in 1:N]
    filter!(pᵢ -> all(pᵢ .> 0), photos)       # drop missing (-1)
    map!(pᵢ -> pᵢ ./ scale, photos, photos)   # normalize
    return photos
end

photos = preprocess_photos(ps, n₁, n₂)

M1 = cams[1][1:2, :]
m1 = cams[1][3, :]

M2 = cams[2][1:2, :]
m2 = cams[2][3, :]


function create_grad(P)
    p = reshape(P, 2, 2) 

    function eq1(x1, x2, x3)
        x = [x1, x2, x3, 1]
        z1 = dot(m1, x)
        z2 = dot(m2, x)

        return 2*((z1*M1[:, 1]' - m1[1]*(M1*x)') * (M1*x - z1*p[:, 1]) + (z2*M2[:, 1]' - m2[1]*(M2*x)') * (M2*x - z2*p[:, 2]))
    end

    function eq2(x1, x2, x3)
        x = [x1, x2, x3, 1]
        z = dot(m1, x)
        z2 = dot(m2, x)

        return 2*((z1*M1[:, 2]' - m1[2]*(M1*x)') * (M1*x - z1*p[:, 1]) + (z2*M2[:, 2]' - m2[2]*(M2*x)') * (M2*x - z2*p[:, 2]))
    end

    function eq3(x1, x2, x3)
        x = [x1, x2, x3, 1]
        z = dot(m1, x)

        return 2*((z1*M1[:, 3]' - m1[3]*(M1*x)') * (M1*x - z1*p[:, 1]) + (z2*M2[:, 3]' - m2[3]*(M2*x)') * (M2*x - z2*p[:, 2]))
    end

    return [eq1, eq2, eq3]
end

function original(x1, x2, x3)
    p = reshape(P, 2, 2)
    x = [x1, x2, x3, 1]

    y1 = M1 * X
    z1 = dot(m1, x)
    p1 = p[:, 1]

    y2 = M2 * X
    z2 = dot(m2, x)
    p2 = p[:, 2]

    return dot((y1 / z1) - p1, (y1 / z1) - p1) + dot((y2 / z2) - p2, (y2 / z2) - p2)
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

reconstructed_points = []

for p in photos

    start = time()
    eqs = create_grad(p)
    println("Time to create equations $(time() - start)")

    start = time()
    solutions = solve(eqs, -ones(3), ones(3))
    println("Time to solve equations $(time() - start)")

    rp = pick_best(solutions, p)
        if rp === nothing
            empty_count += 1
        else
            push!(reconstructed_points, rp)
        end

        if k % 25 == 0
            println("Processed $k / $(length(photos))")
        end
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

plt = scatter(Xc[:,1], Xc[:,2], Xc[:,3],
    markersize=2, legend=false,
    aspect_ratio=:equal,
    xlabel="X", ylabel="Y", zlabel="Z",
    title="Reconstructed points (normalized 3-var)"
)

display(plt)
savefig(plt, "hand_grad.png")
println("Saved plot: points_vision3_normalized.png")