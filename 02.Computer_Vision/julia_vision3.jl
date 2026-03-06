include("../../Julia-Rootfinding/src/CombinedSolver.jl")
using LinearAlgebra, Statistics, Plots
using ForwardDiff
using StaticArrays

function main()
    beginning = time()

    # -----------------------------
    # Load camera + picture data
    # -----------------------------
    include(download("https://gist.githubusercontent.com/PBrdng/46436855f3755c5a959a7c5d6ba7e32b/raw/5e6be8f4c9673f0dd26010b5e0cefc8e953fc1c0/cameras.jl"))
    include(download("https://gist.githubusercontent.com/PBrdng/46436855f3755c5a959a7c5d6ba7e32b/raw/5e6be8f4c9673f0dd26010b5e0cefc8e953fc1c0/pictures.jl"))

    n₁, n₂ = 1, 2
    camera_numbers = (n₁, n₂)

    # -----------------------------
    # Preprocess photos
    # -----------------------------
    function preprocess_photos(ps, n₁::Int, n₂::Int; N::Int=4983, scale::Real=648, keep_zero::Bool=false)
        cols = (2n₁-1, 2n₁, 2n₂-1, 2n₂)
        photos = [ps[i, collect(cols)] for i in 1:N]
        if keep_zero
            filter!(pᵢ -> all(pᵢ .>= 0), photos)
        else
            filter!(pᵢ -> all(pᵢ .> 0), photos)
        end
        map!(pᵢ -> pᵢ ./ scale, photos, photos)
        return photos
    end

    photos = preprocess_photos(ps, n₁, n₂)
    println("Number of photos is $(length(photos))")

    # -----------------------------
    # Precompute camera pieces (Float64)
    # -----------------------------
    A = [SMatrix{2,3,Float64}(cams[i][1:2,1:3]) for i in camera_numbers]  # 2x3
    b = [SVector{2,Float64}(cams[i][1:2,4])     for i in camera_numbers]  # 2
    c = [SVector{3,Float64}(cams[i][3,1:3])     for i in camera_numbers]  # 3
    d = [Float64(cams[i][3,4])                  for i in camera_numbers]  # scalar

    SCALE = 648.0

    # -----------------------------
    # Normalized reprojection objective H(x)
    # Dual-friendly: works for Float64 and ForwardDiff.Dual
    # -----------------------------
    function H_of_x(u::SVector{3,T}, P::SMatrix{2,2,Float64}) where {T<:Real}
        s = zero(T)
        @inbounds for i in 1:2
            yi = A[i]*u + b[i]                               # SVector{2,T}
            zi = (c[i] ⋅ u + d[i]) * T(SCALE)                # T

            if abs(zi) < T(1e-12)
                return T(1e30)
            end

            Pi = SVector{2,T}(P[:, i])                       # convert P column to T
            ri = yi - Pi*zi
            s += ri ⋅ ri
        end
        return s
    end

    # pick best stationary point among solver outputs
    function pick_best(solutions, P)
        isempty(solutions) && return nothing
        vals = map(solutions) do r
            u = SVector{3,Float64}(r[1], r[2], r[3])
            H_of_x(u, P)
        end
        _, idx = findmin(vals)
        return (solutions[idx][1], solutions[idx][2], solutions[idx][3])
    end

    # build 3 scalar equations ∇H(x)=0 as callables
    function make_eqs(P::SMatrix{2,2,Float64})
        f(u) = H_of_x(u, P)  # u may be Dual-typed SVector

        g1 = (a1,a2,a3) -> ForwardDiff.gradient(f, SVector{3,Float64}(a1,a2,a3))[1]
        g2 = (a1,a2,a3) -> ForwardDiff.gradient(f, SVector{3,Float64}(a1,a2,a3))[2]
        g3 = (a1,a2,a3) -> ForwardDiff.gradient(f, SVector{3,Float64}(a1,a2,a3))[3]
        return [g1, g2, g3]
    end

    # -----------------------------
    # Solve per photo
    # -----------------------------
    reconstructed_points = NTuple{3,Float64}[]
    sizehint!(reconstructed_points, length(photos))

    empty_count = 0

    for (k, Pvec) in enumerate(photos)
        P = SMatrix{2,2,Float64}(reshape(Pvec, 2, 2))

        start = time()
        eqs = make_eqs(P)
        println("Created eqs in $(time() - start)")
        flush(stdout)

        start = time()
        sols = solve(eqs, -ones(3), ones(3))   # 3 equations, 3 bounds ✅
        println("Solved eqs in $(time() - start)")
        flush(stdout)

        rp = pick_best(sols, P)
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

    plt = scatter(Xc[:,1], Xc[:,2], Xc[:,3],
        markersize=2, legend=false,
        aspect_ratio=:equal,
        xlabel="X", ylabel="Y", zlabel="Z",
        title="Reconstructed points (normalized 3-var)"
    )

    display(plt)
    savefig(plt, "points_vision3_normalized.png")
    println("Saved plot: points_vision3_normalized.png")
end

main()
