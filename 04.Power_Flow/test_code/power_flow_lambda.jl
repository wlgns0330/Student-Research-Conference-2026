include("../Julia-Rootfinding/src/CombinedSolver.jl")
using NPZ
using PythonCall
using DelimitedFiles
using JSON
np = pyimport("numpy")

# Julia-native: Vector of rows
function poly_from_terms(terms::AbstractVector{<:AbstractVector}, dim::Int)
    exps   = [Int.(t[1:dim]) for t in terms]
    coeffs = [Float64(t[dim+1]) for t in terms]

    return function (x::AbstractVector{<:Real})
        @assert length(x) == dim
        s = 0.0
        @inbounds for (e, c) in zip(exps, coeffs)
            m = 1.0
            for j in 1:dim
                ej = e[j]
                if ej != 0
                    m *= x[j]^ej
                end
            end
            s += c*m
        end
        return s
    end
end

# PythonCall: b is a Python list-of-lists -> convert row-by-row
function poly_from_terms(b::Py, dim::Int)
    # Force b into a numeric 2D numpy array, then to Julia Matrix
    B = pyconvert(Matrix{Float64}, np.asarray(b, dtype=np.float64))

    # Convert matrix rows into Vector{Vector{Float64}} to reuse the method above
    terms = [B[r, :] for r in 1:size(B,1)]
    return poly_from_terms(terms, dim)
end

function main(nodes)
    graph_type = "complete"
    dim = 2*(nodes-1)
    timer = 0
    coeffs = np.load("power_flow_tests/$(graph_type)/$(nodes)_nodes.npy", allow_pickle=true)
    numtests = 10

    dir = "results_jroots2/$(graph_type)"
    mkpath(dir)
    result_file = "$dir/roots_$(nodes)_nodes.jsonl"
    time_file_path = "$dir/times.txt"
    A = []

    println("Starting warmup test for $(nodes) nodes")
    flush(stdout)
    if nodes == 2
        for i in 0:length(coeffs)-1
            blocks_py = coeffs[i]                 # first test's list of blocks
            funcs = [poly_from_terms(blocks_py[j], dim) for j in 0:dim-1]
            f = [(x...) -> f(collect(x)) for f in funcs]
            solve(f,-ones(dim),ones(dim))
        end
    else
        for i in 0:0
            blocks_py = coeffs[i]                 # first test's list of blocks
            funcs = [poly_from_terms(blocks_py[j], dim) for j in 0:dim-1]
            f = [(x...) -> f(collect(x)) for f in funcs]
            solve(f,-ones(dim),ones(dim))
        end
    end

    for i in 0:numtests-1
        println("Tests $(i)")
        flush(stdout)
        blocks_py = coeffs[i]                 # first test's list of blocks
        funcs = [poly_from_terms(blocks_py[j], dim) for j in 0:dim-1]
        f = [(x...) -> f(collect(x)) for f in funcs]

        start = time()
        roots = solve(f,-ones(dim),ones(dim))
        t = time() - start
        push!(A, roots)
        timer += t;
    end

    open(result_file, "w") do io
        JSON.print(io, A)
    end

    # Append time 
    time_file = open(time_file_path, "a")
    write(time_file, "$(nodes) ")
    write(time_file, string(timer / numtests))
    write(time_file, "\n")

end

for i in 5:10
    main(i)
end