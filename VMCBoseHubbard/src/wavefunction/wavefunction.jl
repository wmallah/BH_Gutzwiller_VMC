# wavefunction.jl

"""
Purpose:
    Define the common abstract interface for variational trial states.

Author: Will Mallah
Last Modified: 12/17/2026
"""
abstract type Wavefunction end

# ── Gutzwiller ────────────────────────────────────────────────────────────────

# Pre-generate list of factorial values
const LOGFACTORIAL_TABLE = [loggamma(m + 1) for m in 0:100]

"""
Purpose:
    Store a Gutzwiller variational parameter and normalized log coefficients.

Fields:
    - κ: Gutzwiller variational parameter.
    - log_f: Normalized logarithm of the Gutzwiller coefficients.

Author: Will Mallah
Last Modified: 12/17/2026
"""
struct GutzwillerWavefunction{T <: Real} <: Wavefunction
    κ::T
    log_f::Vector{T}
end

"""
Purpose:
    Construct normalized Gutzwiller coefficients from the variational parameter κ.

Input:
    - κ: Gutzwiller variational parameter.
    - n_max: Maximum allowed site occupancy.
    - logfact: Precomputed factorial logarithms.

Output:
    - A `GutzwillerWavefunction` object.

Author: Will Mallah
Last Modified: 12/17/2026
"""
function GutzwillerWavefunction(κ::Real, n_max::Int; logfact = LOGFACTORIAL_TABLE)
    log_f = [-0.5 * κ * n^2 - 0.5 * logfact[n + 1] for n in 0:n_max]
    log_Z = logsumexp(2 .* log_f)
    log_f .-= 0.5 * log_Z
    return GutzwillerWavefunction(κ, log_f)
end

# ── Jastrow ───────────────────────────────────────────────────────────────────

"""
Purpose:
    Store one gauge-fixed real-space Jastrow potential per distance shell.

Fields:
    - vr: Gauge-fixed Jastrow potentials.

Author: Will Mallah
Last Modified: 12/17/2026
"""
struct JastrowWavefunction{T <: Real} <: Wavefunction
    vr::Vector{T}
    
    """
    Purpose:
        Construct a Jastrow wavefunction and subtract the final potential to fix the gauge.

    Input:
        - vr: Vector of real-space Jastrow potentials.

    Output:
        - A `JastrowWavefunction` object with gauge-fixed potentials.

    Author: Will Mallah
    Last Modified: 12/17/2026
    """
    function JastrowWavefunction(vr::Vector{T}) where {T <: Real}
        vr_gauge_fixed = vr .- vr[end]
        return new{T}(copy(vr_gauge_fixed))
    end
end