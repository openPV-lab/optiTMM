import numpy as np
import pytest
import yaml

from optitmm import ConfigError, Layer, Run, Stack, load_run
from optitmm.cli import main
from optitmm.materials import read_table

RUN_YAML = """
materials_dir: .
stack:
  incident: Air
  layers:
    - {material: Glass, thickness: 1.0e-3, coherent: false}
    - {material: TCO, thickness: 110e-9}
    - {material: Absorber, thickness: 150e-9}
    - {material: {model: [{term: eps_inf, value: 2.25}], name: spacer}, thickness: 10e-9}
    - {material: Metal, thickness: 100e-9}
  exit: Air
wavelengths: {start: 350e-9, stop: 1000e-9, step: 5e-9}
illumination: AM15G
angle_deg: 10
polarization: unpolarized
photopic: photopic
subcells: {cell: [Absorber]}
sweep: {layer: Absorber, start: 50e-9, stop: 250e-9, num: 5}
output: {points_per_layer: 20}
"""


@pytest.fixture
def run_file(data_dir):
    path = data_dir / "device.yaml"
    path.write_text(RUN_YAML)
    return path


def test_yaml_matches_python(run_file, data_dir):
    run = load_run(run_file)
    assert run.stack.names == ("Glass", "TCO", "Absorber", "spacer", "Metal")
    py = Run(
        Stack([Layer("Glass", 1e-3, coherent=False), Layer("TCO", 110e-9), Layer("Absorber", 150e-9),
               Layer({"n": 1.5}, 10e-9, name="spacer"), Layer("Metal", 100e-9)]),
        np.arange(350e-9, 1000.1e-9, 5e-9), materials_dir=data_dir, angle_deg=10, subcells={"cell": ["Absorber"]},
    )
    a, b = run.solve(), py.solve()
    np.testing.assert_allclose(a.R, b.R, atol=1e-12)
    assert a.jsc_subcells["cell"] == pytest.approx(b.jsc_subcells["cell"])


def test_unknown_keys_rejected(data_dir):
    cfg = yaml.safe_load(RUN_YAML)
    cfg["wavelenghts"] = cfg.pop("wavelengths")
    path = data_dir / "bad.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ConfigError, match="wavelenghts"):
        load_run(path)


def test_cli_writes_simsalabim_files(run_file, data_dir, capsys):
    out = data_dir / "out"
    assert main(["run", str(run_file), "--out", str(out), "--plot"]) == 0
    assert "Jsc_max cell" in capsys.readouterr().out
    rta = read_table(out / "RTA.txt", ["lambda", "R", "T", "A_Absorber"])
    assert rta["lambda"].size == 131
    gen = read_table(out / "gen_profile_cell.txt", ["x", "G_ehp"])
    assert gen["x"].size == 20 and np.all(gen["G_ehp"] > 0)
    summary = (out / "summary.txt").read_text()
    for key in ("Jsc_max_subcell_cell", "Jsc_parasitic", "AVT", "LUE"):
        assert key in summary
    sweep = read_table(out / "sweep.txt", ["thickness", "Jsc_cell"])
    assert sweep["thickness"].size == 5
    assert (out / "run.yaml").read_text() == RUN_YAML
    for png in ("RTA.png", "generation.png", "sweep.png"):
        assert (out / png).stat().st_size > 0


def test_cli_reports_errors(data_dir, capsys):
    path = data_dir / "broken.yaml"
    path.write_text("stack: {layers: [{material: Nope, thickness: 1e-7}]}\n")
    assert main(["run", str(path)]) == 2
    assert "not found" in capsys.readouterr().err
