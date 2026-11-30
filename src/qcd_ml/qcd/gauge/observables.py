"""QCD observables that are computed on the gauge field.

"""
import torch
from ...base.paths import PathBuffer
from ...base.operations import SU3_group_compose, _mul
from ...util.tensor import levi_civita_index_and_sign_iterator

def plaquette_field(U: torch.Tensor, _gpt_compat: bool = False) -> torch.Tensor:
    """
    Plaquette field of a gauge field. See [1]_ [2]_.

    If ``_gpt_compat=True``, the field is rescaled to match gpt's conventions.

    .. [1]: 10.1103/PhysRevD.10.2445
    .. [2]: 10.1007/978-3-642-01850-3
    """
    Nd = 4
    ndims = 3
    Hp = lambda mu, lst: lst + [(mu, 1)]
    Hm = lambda mu, lst: lst + [(mu, -1)]

    gpt_rescale_factor = 2 / Nd / (Nd - 1) / ndims

    plaquette_paths = [[
            list(reversed(Hp(mu, Hp(nu, Hm(mu, Hm(nu, []))))))
             for nu in range(4)] for mu in range(4)]

    untraced_plaquettes = [[PathBuffer(U, pmunu).gauge_transport_matrix  for pmunu in pmu] for pmu in plaquette_paths]
    untraced_plaquette = torch.zeros_like(U[0])

    for mu, pmu in enumerate(untraced_plaquettes):
        for pmunu in pmu[:mu]:
            untraced_plaquette += pmunu
    plaquette_field = torch.einsum("abcdii->abcd", untraced_plaquette).real

    if _gpt_compat:
        return plaquette_field * gpt_rescale_factor
    else:
        return plaquette_field

def _traceless_projection(M: torch.Tensor) -> torch.Tensor:
    """Subtract the color trace from a matrix-valued field."""
    Nc = M.shape[-1]
    trace = M.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    identity = torch.eye(Nc, dtype=M.dtype, device=M.device)
    return M - trace[..., None, None] / Nc * identity

def topological_charge_density_clover(U: torch.Tensor, _gpt_compat: bool = False, _traceless: bool = False) -> torch.Tensor:
    """
    The topological charge density field :math:`q(n)` [1]_ [2]_ using the clover
    field strength [3]_.

    If ``_gpt_compat=True``, the field is rescaled to match gpt's conventions.
    If ``_traceless=True``, the color trace is subtracted from each clover field-strength tensor before computing the topological charge density.

    .. [1]: 10.1007/BF02029132
    .. [2]: 10.1007/978-3-642-01850-3
    .. [3]: 10.1016/0550-3213(85)90002-1
    """
    if _gpt_compat is True and _traceless is True:
        raise ValueError(
            f"_gpt_compat=True requires _traceless=False, got _gpt_compat={_gpt_compat} and _traceless={_traceless}."
        )
    Hp = lambda mu, lst: lst + [(mu, 1)]
    Hm = lambda mu, lst: lst + [(mu, -1)]

    clover_paths = [[[
                Hm(mu, Hm(nu, Hp(mu, Hp(nu, []))))
                , Hm(nu, Hp(mu, Hp(nu, Hm(mu, []))))
                , Hp(nu, Hm(mu, Hm(nu, Hp(mu, []))))
                , Hp(mu, Hp(nu, Hm(mu, Hm(nu, []))))
                ] for nu in range(4)] for mu in range(4)]

    clover_terms = [[[PathBuffer(U, pi).gauge_transport_matrix for pi in pnu] for pnu in pmu] for pmu in clover_paths]
    Qmunu = [[sum(pnu) / 4 for pnu in pmu] for pmu in clover_terms]
    Fmunu = [[Qmunu[mu][nu] - Qmunu[nu][mu] for nu in range(4)] for mu in range(4)]
    if _traceless is True:
        Fmunu = [[_traceless_projection(F) for F in row] for row in Fmunu]

    identity = torch.zeros_like(Fmunu[0][0])
    identity[:,:,:,:] = torch.eye(3,3, dtype=torch.cdouble)

    q_field = 0
    for (mu,nu,rho,sigma), sgn in levi_civita_index_and_sign_iterator(4):
        q_field += sgn * torch.einsum("abcdii->abcd", identity - SU3_group_compose(Fmunu[mu][nu], Fmunu[rho][sigma]))

    if not _gpt_compat:
        rescale = 16.0 / (32.0 * torch.pi**2) * (0.125**2.0)
    else:
        rescale = 16.0 / (32.0 * torch.pi**2) * (0.125**2.0) * _mul(U.shape[1:5])
    return q_field * rescale

def topological_charge_density_plaquette(U: torch.Tensor, _traceless: bool = False) -> torch.Tensor:
    r"""
    The topological charge density field :math:`q(n)` using the plaquette field
    strength.

    .. math::

        q(n) = \frac{1}{32\pi^2} \epsilon_{\mu\nu\rho\sigma} \mbox{Tr}\left(\frac{U_{\mu\nu}(x) - U_{\mu\nu}^\dagger(x)}{2i}\frac{U_{\rho\sigma}(x) - U_{\rho\sigma}^\dagger(x)}{2i}\right)

    If ``_traceless=True``, the color trace is subtracted from each plaquette field-strength tensor before computing the topological charge density.

    See 10.1103/PhysRevLett.128.032003.
    """
    Nd = 4
    ndims = 3
    Hp = lambda mu, lst: lst + [(mu, 1)]
    Hm = lambda mu, lst: lst + [(mu, -1)]

    gpt_rescale_factor = 2 / Nd / (Nd - 1) / ndims

    plaquette_paths = [[
            list(reversed(Hp(mu, Hp(nu, Hm(mu, Hm(nu, []))))))
             for nu in range(4)] for mu in range(4)]

    untraced_plaquettes = [[PathBuffer(U, pmunu).gauge_transport_matrix  for pmunu in pmu] for pmu in plaquette_paths]

    q_field = 0
    for (mu,nu,rho,sigma), sgn in levi_civita_index_and_sign_iterator(4):
        term_a = (untraced_plaquettes[mu][nu] - untraced_plaquettes[mu][nu].adjoint()) / (2j)
        term_b = (untraced_plaquettes[rho][sigma] - untraced_plaquettes[rho][sigma].adjoint()) / (2j)
        if _traceless is True:
            term_a = _traceless_projection(term_a)
            term_b = _traceless_projection(term_b)
        q_field += sgn * torch.einsum("abcdii->abcd", SU3_group_compose(term_a, term_b))

    return q_field / 32 / torch.pi**2