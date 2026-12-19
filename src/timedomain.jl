# Methods on TimeDomainRadioData's containers. A `DynamicSpectrum` carries its own
# frequencies and sampling time, and is put highest-frequency first with
# `descending`, so none of `fₕ`, `Δf`, `δt` need to be passed. Level `i` sums
# input samples `(u - 1) * 2^(i - 1) + 1 : u * 2^(i - 1)` into its sample `u`,
# lagged from the highest frequency, so every level keeps the input's start
# time, sampled every `2^(i - 1) * δt`, with the highest frequency as its
# `reffreq`.

"""
    nsamples(plan::TreePlan, spec::DynamicSpectrum, i = 1)

Number of fully dedispersed samples at level `i` of `plan` from `spec`.
"""
nsamples(plan::TreePlan, spec::DynamicSpectrum, i::Integer = 1) = nsamples(plan, nsamples(spec), i)

wrap(outs::AbstractVector{<:AbstractMatrix}, spec::DynamicSpectrum, plan::TreePlan) = [
    DMTransform(outs[i], dms(plan, i), 2^(i - 1) * sampletime(spec), starttime(spec), info(spec),
                fhigh(spec))
    for i ∈ eachindex(outs)
]

