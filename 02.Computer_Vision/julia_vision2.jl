include("../../Julia-Rootfinding/src/CombinedSolver.jl")
using DynamicPolynomials, Plots, LinearAlgebra, Statistics


beginning = time()

# download camera and pictures data and load it
include(download("https://gist.githubusercontent.com/PBrdng/46436855f3755c5a959a7c5d6ba7e32b/raw/5e6be8f4c9673f0dd26010b5e0cefc8e953fc1c0/cameras.jl"))
include(download("https://gist.githubusercontent.com/PBrdng/46436855f3755c5a959a7c5d6ba7e32b/raw/5e6be8f4c9673f0dd26010b5e0cefc8e953fc1c0/pictures.jl"))
n₁, n₂ = 1, 2
camera_numbers = [n₁, n₂]

# Unknowns (7 variables)
@polyvar x1 x2 x3 t1 t2 l1 l2

# Convenience
x = [x1, x2, x3]

var = (x1, x2, x3)

function preprocess_photos(ps, n₁::Int, n₂::Int; N::Int=4983, scale::Real=648)
    cols = (2n₁-1, 2n₁, 2n₂-1, 2n₂)
    photos = [ps[i, collect(cols)] for i in 1:N]
    filter!(pᵢ -> all(pᵢ .> 0), photos)       # drop missing (-1)
    map!(pᵢ -> pᵢ ./ scale, photos, photos)   # normalize
    return photos
end

photos = preprocess_photos(ps, n₁, n₂)
println("Number of photos is $(length(photos))")

function reconstruction_from_critical_points(r, pᵢ, G)
    if isempty(r)
        return nothing
    end

    N = map(r) do rᵢ
        G(x => rᵢ[1:3])   # evaluate G at x,t from this critical point
    end

    _, idx = findmin(N)
    return r[idx][1:3]
end

reconstructed_points = []
for P in photos
    start = time()

    p = reshape(P, 2, 2) 
    y = [cams[i][1:2,:]*[x; 1] for i in camera_numbers]
    z = [cams[i][3,:] ⋅ [x; 1] for i in camera_numbers] .* 648

    g = [y[i] - p[:,i] .* z[i] for i in 1:2]
    G = sum(gᵢ ⋅ gᵢ for gᵢ in g)

    grad = differentiate.(G, var)

    function grad_to_callable(grad)
        functions = []
        for f in grad
            function func(a1, a2, a3)
                point = [a1, a2, a3]
                return f(x => point)
            end
            push!(functions, func)
        end
        return functions
    end

    eqs = grad_to_callable(grad)

    mid = time()
    # println("Creating function took $(mid - start) seconds")

    start = time()
    solutions = solve(eqs, -ones(3), ones(3))
    # println("Solving took $(time() - start) seconds")
    # flush(stdout)
    push!(reconstructed_points, reconstruction_from_critical_points(solutions, p, G))
end

gr()  # pick a backend explicitly (usually works on clusters too)

reconstructed_points = [r for r in reconstructed_points if r !== nothing]

println(length(reconstructed_points))
println(time() - beginning)

X = reduce(vcat, (reshape(collect(r), 1, 3) for r in reconstructed_points))

μ  = vec(mean(X, dims=1))
Xc = X .- μ'
Xc ./= maximum(norm.(eachrow(Xc)))

plt = scatter(Xc[:,1], Xc[:,2], Xc[:,3],
    markersize=2, legend=false,
    aspect_ratio=:equal,
    xlabel="X", ylabel="Y", zlabel="Z",
    title="Reconstructed points"
)

display(plt)                 # important in scripts
savefig(plt, "points_vision2.png")   # guaranteed output
println("Saved plot")


