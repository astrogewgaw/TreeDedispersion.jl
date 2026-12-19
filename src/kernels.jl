"""
    butterfly!(Y, X, c, a, b, d, n)

One pair of the tree's butterflies, for `t ∈ 1:n`:

    Y[t, c] = X[t, a] + X[t + d, b]
    Y[t, c + 1] = X[t, a] + X[t + d + 1, b]

Columns `a` and `b` hold delay `d` of two adjacent groups of rows, the upper
group in `a`; columns `c` and `c + 1` get delays `2d` and `2d + 1` of the group
they form.
"""
@inline function butterfly!(
        Y::AbstractMatrix, X::AbstractMatrix, c::Int, a::Int, b::Int, d::Int, n::Int
    )
    @inbounds @simd ivdep for t in 1:n
        x = X[t, a]
        Y[t, c] = x + X[t + d, b]
        Y[t, c + 1] = x + X[t + d + 1, b]
    end
    return Y
end

"""
    tree!(X, Y, r, n)

The Taylor tree of rank `r` on the `2^r` rows held in the columns of `X`, with
`n` valid samples each, using `Y` as scratch. Returns whichever of `X` and `Y`
ends up holding the result: column `k + 1` holds output `k` (`0 ≤ k < 2^r`),
the sum of every row `j` at lag `L(j, k)`, for its first `n - 2^r + 1`
samples. Both must have at least `n` rows and `2^r` columns.

Stage `s` merges groups of `2^s` rows into groups of `2^(s + 1)`. Delays are
kept in natural order: column `g * 2^s + d + 1` holds delay `d` of group `g`.
"""
function tree!(X::AbstractMatrix, Y::AbstractMatrix, r::Int, n::Int)
    for s in 0:(r - 1)
        h = 1 << s
        n -= h
        for g in 0:((1 << (r - s - 1)) - 1), d in 0:(h - 1)
            a = 2g * h + d + 1
            butterfly!(Y, X, 2g * h + 2d + 1, a, a + h, d, n)
        end
        X, Y = Y, X
    end
    return X
end

"""
    downsample2(X, A)

`D[u, c] = A(X[2u - 1, c]) + A(X[2u, c])`, for each of the `fld(size(X, 1), 2)`
pairs of adjacent samples of every column of `X`, on `Threads.nthreads()`
tasks.
"""
function downsample2(X::AbstractMatrix, ::Type{A}) where {A}
    D = Matrix{A}(undef, size(X, 1) ÷ 2, size(X, 2))
    Threads.@threads for c in axes(X, 2)
        @inbounds @simd for u in axes(D, 1)
            D[u, c] = A(X[2u - 1, c]) + A(X[2u, c])
        end
    end
    return D
end
