import torch 

from qcd_ml.qcd.dirac import dirac_wilson, dirac_wilson_clover


def test_dirac_wilson_precomputed(config_1500, psi_test, psi_Dw1500_m0p5_psitest):
    w = dirac_wilson(config_1500, -0.5)
    expect = psi_Dw1500_m0p5_psitest

    got = w(psi_test)

    assert torch.allclose(expect, got)


def test_dirac_wilson_clover_precomputed(config_1500, psi_test, psi_Dwc1500_m0p5_psitest):
    w = dirac_wilson_clover(config_1500, -0.5, 1)
    expect = psi_Dwc1500_m0p5_psitest

    got = w(psi_test)

    assert torch.allclose(expect, got)


def apply_decomposed(w, v):
    result = w.apply_diag(v)
    for mu in range(4):
        result = result + w.apply_pos_hop(v, mu) + w.apply_neg_hop(v, mu)

    return result


def test_dirac_wilson_decomposition(config_1500, psi_test):
    w = dirac_wilson(config_1500, -0.5)
    expect = w(psi_test)

    got = apply_decomposed(w, psi_test)

    assert torch.allclose(expect, got)


def test_dirac_wilson_dag_decomposition(config_1500, psi_test):
    w = dirac_wilson(config_1500, -0.5, dag=True)
    expect = w(psi_test)

    got = apply_decomposed(w, psi_test)

    assert torch.allclose(expect, got)


def test_dirac_wilson_clover_decomposition(config_1500, psi_test):
    w = dirac_wilson_clover(config_1500, -0.5, 1)
    expect = w(psi_test)

    got = apply_decomposed(w, psi_test)

    assert torch.allclose(expect, got)


def test_dirac_wilson_clover_dag_decomposition(config_1500, psi_test):
    w = dirac_wilson_clover(config_1500, -0.5, 1, dag=True)
    expect = w(psi_test)

    got = apply_decomposed(w, psi_test)

    assert torch.allclose(expect, got)


def test_dirac_wilson_clover_decomposition_boundary_phases(config_1500, psi_test):
    w = dirac_wilson_clover(config_1500, -0.5, 1, boundary_phases=[1, 1, 1, -1])
    expect = w(psi_test)

    got = apply_decomposed(w, psi_test)

    assert torch.allclose(expect, got)


def test_dirac_wilson_clover_dag_decomposition_boundary_phases(config_1500, psi_test):
    w = dirac_wilson_clover(config_1500, -0.5, 1, dag=True, boundary_phases=[1, 1, 1, -1])
    expect = w(psi_test)

    got = apply_decomposed(w, psi_test)

    assert torch.allclose(expect, got)


def test_dirac_wilson_clover_dag_is_adjoint_boundary_phases(config_1500):
    torch.manual_seed(42)
    v = torch.randn(*config_1500.shape[1:5], 4, 3, dtype=torch.cdouble)
    w = torch.randn(*config_1500.shape[1:5], 4, 3, dtype=torch.cdouble)
    D = dirac_wilson_clover(config_1500, -0.5, 1, boundary_phases=[1, 1, 1, -1])
    D_dag = dirac_wilson_clover(config_1500, -0.5, 1, dag=True, boundary_phases=[1, 1, 1, -1])

    w_D_v = torch.sum(w.conj() * D(v))
    Ddag_w_v = torch.sum(D_dag(w).conj() * v)

    assert torch.allclose(w_D_v, Ddag_w_v)
