# system.jl

"""
Purpose:
    Store the physical parameters and lattice of a Bose-Hubbard system.

Fields:
    - t: Hopping amplitude.
    - U: On-site interaction strength.
    - N: Total number of particles.
    - lattice: Lattice geometry used by the system.

Author: Will Mallah
Last Modified: 12/17/2026
"""
struct System{T <: Real}
    t::T
    U::T
    N::Int
    lattice::AbstractLattice
end