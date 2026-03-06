include("../Julia-Rootfinding/src/CombinedSolver.jl")
using NPZ
using PythonCall
using DelimitedFiles
using JSON
np = pyimport("numpy")

# Change efficient coeffs into coeff matrix
function create_coeff_matrix(coeffs, nodes, test_num, func_num)
    dim = 2 * (nodes - 1)

    # shape = [dim] + [(deg+1)]*dim
    shape = ntuple(_ -> 3, dim)

    block_py = coeffs[test_num-1, func_num-1]
    block = np.asarray(block_py, dtype=np.float64)  # or dtype=np.float64
    
    # Initialize coefficient matrix with zeros
    coeff_matrix = zeros(shape)
    coeff_data = pyconvert(Array{Float64}, block)
    
    # coordinates: test_num[:, :, 1:dim]
    coordinates = Int.(coeff_data[:, 1:dim])

    # values: test_num[:, :, dim+1]
    values = coeff_data[:, dim+1]

    N = size(coordinates, 1)

    for i in 1:N
        idx = Tuple(Int.(coordinates[i, :]) .+ 1)   # convert to Int, shift if zero-based
        coeff_matrix[idx...] = values[i]
    end
    return coeff_matrix
end

function main(nodes)
    dim = 2*(nodes-1)
    timer = 0
    graph_type = "complete"
    coeffs = np.load("power_flow_tests/$(graph_type)/$(nodes)_nodes.npy", allow_pickle=true)
    numtests = 10

    dir = "results_jroots/$(graph_type)"
    mkpath(dir)
    result_file = "$dir/roots_$(nodes)_nodes.jsonl"
    time_file_path = "$dir/times.txt"
    A = []

    println("Starting warmup test for $(nodes) nodes")
    if nodes == 2
        for i in 1:len(coeffs) - 1
            f = [MultiPower(to_python(create_coeff_matrix(coeffs, nodes, i, j))) for j in 1:dim];
            solve(f,-ones(dim),ones(dim))
        end
    else
        for i in 1:1
            f = [MultiPower(to_python(create_coeff_matrix(coeffs, nodes, i, j))) for j in 1:dim];
            solve(f,-ones(dim),ones(dim))
        end
    end
    
    println("Starting main tests")
    flush(stdout)
    for i in 1:numtests
        f = [MultiPower(to_python(create_coeff_matrix(coeffs, nodes, i, j))) for j in 1:dim];
        ans = @timed solve(f,-ones(dim),ones(dim))
        push!(A, ans.value;)
        timer += ans.time;
    end

    open(result_file, "w") do io
        JSON.print(io, A)
    end

    # Append time 
    time_file = open(time_file_path, "a")
    write(time_file, "$(nodes) ")
    write(time_file, string(timer / length(numtests)))
    write(time_file, "\n")

end

for i in 6:10
    main(i)
end