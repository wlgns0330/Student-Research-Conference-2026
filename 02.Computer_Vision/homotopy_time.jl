using HomotopyContinuation, LinearAlgebra, Plots, Statistics

beginning = time()

# download camera and pictures data and load it
include(download("https://gist.githubusercontent.com/PBrdng/46436855f3755c5a959a7c5d6ba7e32b/raw/5e6be8f4c9673f0dd26010b5e0cefc8e953fc1c0/cameras.jl"))
include(download("https://gist.githubusercontent.com/PBrdng/46436855f3755c5a959a7c5d6ba7e32b/raw/5e6be8f4c9673f0dd26010b5e0cefc8e953fc1c0/pictures.jl"))
n₁, n₂ = 1, 2
camera_numbers = [n₁, n₂]

@var x[1:3]
@var t[1:2]
@var p[1:2,1:2]

y = [cams[i][1:2,:]*[x; 1] for i in camera_numbers]
z = [cams[i][3,:] ⋅ [x; 1] for i in camera_numbers] .* 648


g = [t[i] .* y[i] - p[:,i] for i in 1:2]
G = sum(gᵢ ⋅ gᵢ for gᵢ in g)
# G is the function that we want to optimize

@var λ[1:2] # the Lagrance multipliers
L = G - sum(λ[i] * (t[i] * z[i] - 1) for i in 1:2)
∇L = differentiate(L, [x;t;λ])
F = System(∇L; variables = [x;t;λ], parameters = vec(p))

#first, we need to preprocess the photo data
photos = [ps[i, [2 * n₁ - 1, 2 * n₁, 2 * n₂ - 1, 2 * n₂]] for i in 1:4983]

# the data from the dataset is incomplete.
# the cameras did not take pictures of all world points.
# if a world point was not captured, the entry in the data set is -1.
filter!(pᵢ -> all(pᵢ .> 0), photos)

# we divide the photo coordinates by 648
# to work with coordinates between 0 and 1
# (as explained above)
map!(pᵢ -> pᵢ./648, photos, photos)
println("Number of photos is $(length(photos))")

start = time()
p₀ = photos[1]
res1 = solve(F; target_parameters = p₀)
println("t1 = ", time() - start)
println(res1)              # forces the summary display

start = time()
p₀ = photos[2]
res2 = solve(F; target_parameters = p₀)
println("t2 = ", time() - start)
println(res2)              # forces the summary display




# function reconstruction_from_critical_points(R, pᵢ, G)
# 	r = real_solutions(R)
# 	N = map(r) do rᵢ
# 		G([x;t] => rᵢ[1:5], vec(p) => pᵢ)
# 	end
# 	i = findmin(N)

# 	return r[i[2]][1:3]
# end


# reconstructed_points = solve(
#     F,
#     start;
#     start_parameters =  p₀,
#     target_parameters = photos,
#     transform_result = (R,pᵢ) -> reconstruction_from_critical_points(R,pᵢ,G)
# )

# println(length(reconstructed_points))
# println(time() - beginning)

# # suppose reconstructed_points is an array of vectors
# # e.g. Vector{Vector{Float64}} or Matrix

# gr()  # pick a backend explicitly (usually works on clusters too)

# X = reduce(vcat, (reshape(collect(r), 1, 3) for r in reconstructed_points))

# μ  = vec(mean(X, dims=1))
# Xc = X .- μ'
# Xc ./= maximum(norm.(eachrow(Xc)))

# plt = scatter(Xc[:,1], Xc[:,2], Xc[:,3],
#     markersize=2, legend=false,
#     aspect_ratio=:equal,
#     xlabel="X", ylabel="Y", zlabel="Z",
#     title="Reconstructed points"
# )

# display(plt)                 # important in scripts
# savefig(plt, "points_homotopy.png")   # guaranteed output
# println("Saved plot to points.png")