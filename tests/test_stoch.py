import io
import multiprocessing
from pathlib import Path

import numpy as np
import pytest

from qcore import coordinates, geo
from source_modelling import parse_utils
from source_modelling.sources import Plane
from source_modelling.stoch import (
    StochFile,
    StochHeader,
    StochPlane,
    _plane_from_header,
    _read_stoch_header,
    _read_stoch_plane,
)

STOCH_PATH = Path("tests") / "stoch" / "realisation.stoch"


def spherical_strike(plane: Plane) -> float:
    """The plane strike as a spherical great-circle bearing.

    ``Plane.strike`` is the WGS84 ellipsoidal azimuth (grid bearing plus
    meridian convergence). Header strikes in these files use the spherical
    great-circle convention of the legacy tools, which differs by up to
    ~0.2 degrees, so the plane geometry is compared in that convention.
    """
    return coordinates.nztm_bearing_to_great_circle_bearing(
        plane.corners[0, :2], plane.length, plane.strike_grid
    )


@pytest.fixture
def bad_header_file(tmp_path: Path) -> Path:
    stoch_filepath = tmp_path / "bad_header_file"
    with open(stoch_filepath, "w") as f:
        f.write("-1")
    return stoch_filepath


@pytest.fixture
def sample_header() -> io.StringIO:
    return io.StringIO("174.5  -41.3  10  5  1.0  1.0  45  60 90  0.5  2.5  1.5")


@pytest.fixture
def sample_stoch_file(tmp_path: Path) -> Path:
    """Create a temporary stoch file for testing."""
    stoch_filepath = tmp_path / "stoch_file"
    with open(stoch_filepath, "w") as f:
        f.write("""1
        174.5 -41.3 3 2 1.0 1.0 45 60 90 0.5 2.5 1.5
        1.0 2.0 3.0 4.0 5.0 6.0
        0.1 0.2 0.3 0.4 0.5 0.6
        0.01 0.02 0.03 0.04 0.05 0.06
        """)
    return stoch_filepath


@pytest.fixture
def sample_stoch_file_multi_plane(tmp_path: Path) -> Path:
    """Create a temporary stoch file with multiple planes for testing."""
    stoch_filepath = tmp_path / "stoch_file"
    with open(stoch_filepath, "w") as f:
        f.write("""2
        174.5 -41.3 2 2 1.0 1.0 45 60 90 0.5 2.5 1.5
        1.0 2.0 3.0 4.0
        0.1 0.2 0.3 0.4
        0.01 0.02 0.03 0.04
        175.0 -42.0 2 2 2.0 2.0 30 40 80 1.0 3.0 2.0
        5.0 6.0 7.0 8.0
        0.5 0.6 0.7 0.8
        0.05 0.06 0.07 0.08
        """)
    return stoch_filepath


@pytest.fixture
def truncated_stoch_file(tmp_path: Path) -> Path:
    """A stoch file that claims 2 planes but only contains 1."""
    stoch_filepath = tmp_path / "truncated_stoch_file"
    with open(stoch_filepath, "w") as f:
        f.write("""2
        174.5 -41.3 2 2 1.0 1.0 45 60 90 0.5 2.5 1.5
        1.0 2.0 3.0 4.0
        0.1 0.2 0.3 0.4
        0.01 0.02 0.03 0.04
        """)
    return stoch_filepath


@pytest.fixture
def sample_stoch_file_plane(tmp_path: Path) -> Path:
    plane_file = tmp_path / "stoch_file"
    with open(plane_file, "w") as f:
        f.write(
            "174.5  -41.3  2  2  1.0  1.0  45  60 90  0.5  2.5 1.5 1.0 2.0 3.0 4.0 0.1 0.2 0.3 0.4 0.01 0.02 0.03 0.04"
        )
    return plane_file


def test_read_stoch_header_from_file(sample_header: io.StringIO):
    """Test reading a header from an actual file-like object."""
    # Read the header
    header = _read_stoch_header(sample_header)

    # Verify the header values
    assert header.longitude == 174.5
    assert header.latitude == -41.3
    assert header.nx == 10
    assert header.ny == 5
    assert header.dx == 1.0
    assert header.dy == 1.0
    assert header.strike == 45
    assert header.dip == 60
    assert header.average_rake == 90
    assert header.dtop == 0.5
    assert header.shypo == 2.5
    assert header.dhypo == 1.5


def test_read_stoch_plane_from_file(sample_stoch_file_plane: Path):
    """Test reading a plane from an actual file-like object."""
    # Prepare a file-like object with plane data
    # Read the plane
    with open(sample_stoch_file_plane, "r") as handle:
        plane = _read_stoch_plane(handle)

    # Verify the plane header
    assert plane.header.longitude == 174.5
    assert plane.header.latitude == -41.3
    assert plane.header.nx == 2
    assert plane.header.ny == 2

    # Verify the arrays
    assert plane.slip.shape == (2, 2)
    assert plane.rise.shape == (2, 2)
    assert plane.trup.shape == (2, 2)

    # Check specific values

    assert plane.slip == pytest.approx(
        np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), abs=1e-5
    )

    assert plane.rise == pytest.approx(
        np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32), abs=1e-5
    )
    assert plane.trup == pytest.approx(
        np.array([[0.01, 0.02], [0.03, 0.04]], dtype=np.float32), abs=1e-5
    )


def test_stoch_file_initialization(sample_stoch_file: Path):
    """Test initializing a StochFile from a real file."""
    # Initialize the StochFile with the sample file
    stoch_file = StochFile.from_file(sample_stoch_file)

    # Verify the file was read correctly
    assert len(stoch_file.data) == 1

    # Check the plane header
    plane = stoch_file.data[0]
    assert plane.header.longitude == 174.5
    assert plane.header.latitude == -41.3
    assert plane.header.nx == 3
    assert plane.header.ny == 2

    # Check the arrays
    assert plane.slip.shape == (2, 3)
    assert plane.rise.shape == (2, 3)
    assert plane.trup.shape == (2, 3)

    # Check specific values in slip array
    expected_slip = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    assert plane.slip == pytest.approx(expected_slip)


def test_stoch_file_properties(sample_stoch_file: Path):
    """Test the properties of a StochFile."""
    # Initialize the StochFile with the sample file
    stoch_file = StochFile.from_file(sample_stoch_file)

    # Test the slip property
    slip_arrays = stoch_file.slip
    assert len(slip_arrays) == 1
    assert slip_arrays[0].shape == (2, 3)

    # Test the rise property
    rise_arrays = stoch_file.rise
    assert len(rise_arrays) == 1
    assert rise_arrays[0].shape == (2, 3)

    # Test the trup property
    trup_arrays = stoch_file.trup
    assert len(trup_arrays) == 1
    assert trup_arrays[0].shape == (2, 3)

    # Test the planes property
    planes = stoch_file.planes
    assert len(planes) == 1

    # The header point is the midpoint of the top edge, not the centroid.
    top_centre = planes[0].fault_coordinates_to_wgs_depth_coordinates(
        np.array([0.5, 0.0])
    )
    assert top_centre == pytest.approx([-41.3, 174.5, 500])

    assert planes[0].bounds[0, 2] == pytest.approx(500)
    assert planes[0].width == pytest.approx(2)
    assert planes[0].dip == pytest.approx(60)
    assert planes[0].length == pytest.approx(3)
    assert spherical_strike(planes[0]) == pytest.approx(45, abs=0.1)


def test_multiple_planes(sample_stoch_file_multi_plane: Path):
    """Test reading a file with multiple planes."""
    # Initialize the StochFile with the multi-plane sample file
    stoch_file = StochFile.from_file(sample_stoch_file_multi_plane)

    # Verify the file was read correctly
    assert len(stoch_file.data) == 2

    # Check the first plane
    plane1 = stoch_file.data[0]
    assert plane1.header.longitude == 174.5
    assert plane1.header.latitude == -41.3
    assert plane1.header.nx == 2
    assert plane1.header.ny == 2

    # Check the second plane
    plane2 = stoch_file.data[1]
    assert plane2.header.longitude == 175.0
    assert plane2.header.latitude == -42.0
    assert plane2.header.nx == 2
    assert plane2.header.ny == 2

    # Check the slip arrays
    slip_arrays = stoch_file.slip
    assert len(slip_arrays) == 2
    assert slip_arrays[0] == pytest.approx(np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert slip_arrays[1] == pytest.approx(
        np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32)
    )


def test_real_world_stoch():
    """Test reading a real-world stochastic file."""
    stoch_file = StochFile.from_file(STOCH_PATH)

    # Check the plane headers
    headers = [plane.header for plane in stoch_file.data]
    assert headers == [
        StochHeader(
            172.1811, -43.5095, 4, 4, 2.00, 2.00, 150, 54, 255, 1.40, 1.83, 5.77
        ),
        StochHeader(
            172.1255, -43.5728, 4, 5, 2.00, 2.00, 35, 70, 39, 0.97, -999.00, -999.00
        ),
        StochHeader(
            172.0362, -43.5808, 8, 5, 2.00, 2.00, 303, 75, 127, 0.48, -999.00, -999.00
        ),
        StochHeader(
            172.1871, -43.5920, 9, 5, 2.00, 2.00, 86, 80, 55, 0.49, -999.00, -999.00
        ),
        StochHeader(
            172.3556, -43.5759, 6, 4, 2.00, 2.00, 86, 78, 65, 0.49, -999.00, -999.00
        ),
        StochHeader(
            172.3115, -43.5509, 6, 5, 2.00, 2.00, 40, 80, 64, 1.49, -999.00, -999.00
        ),
        StochHeader(
            171.9397, -43.5815, 3, 4, 2.00, 2.00, 216, 50, 79, 0.88, -999.00, -999.00
        ),
    ]

    # Check the arrays
    for slip, trise, trup, plane_data in zip(
        stoch_file.slip, stoch_file.rise, stoch_file.trup, stoch_file.data
    ):
        assert slip.shape == (plane_data.header.ny, plane_data.header.nx)
        assert trise.shape == (plane_data.header.ny, plane_data.header.nx)
        assert trup.shape == (plane_data.header.ny, plane_data.header.nx)

    # Check specific values in first slip array
    assert stoch_file.slip[0] == pytest.approx(
        np.array(
            [
                [59, 139, 157, 200],
                [195, 153, 103, 223],
                [221, 161, 159, 217],
                [284, 179, 312, 115],
            ],
            dtype=np.float32,
        )
    )
    for patches, plane_data in zip(stoch_file.patch_centres, stoch_file.data):
        assert patches.shape == (plane_data.header.ny, plane_data.header.nx, 3)
        nztm_patches = coordinates.wgs_depth_to_nztm(patches)
        dip_diff = np.linalg.norm(np.diff(nztm_patches, axis=0), axis=2)
        strike_diff = np.linalg.norm(np.diff(nztm_patches, axis=1), axis=2)
        assert dip_diff == pytest.approx(np.full_like(dip_diff, 2000))
        assert strike_diff == pytest.approx(np.full_like(strike_diff, 2000))


@pytest.mark.parametrize("dip", [20, 45, 60, 85, 90])
@pytest.mark.parametrize("strike", [0, 45, 150, 255, 303])
def test_planes_anchor_top_centre(tmp_path: Path, strike: int, dip: int):
    """The header point is the top-centre: the grid hangs down dip from it."""
    stoch_filepath = tmp_path / "stoch_file"
    stoch_filepath.write_text(
        f"1\n172.5 -43.5 4 3 2.0 1.5 {strike} {dip} 90 0.8 0.0 2.0\n" + "1.0 " * 36
    )
    (plane,) = StochFile.from_file(stoch_filepath).planes

    assert plane.length == pytest.approx(8.0)
    assert plane.width == pytest.approx(4.5)
    assert plane.dip == pytest.approx(dip)
    if dip != 90:  # a vertical plane's strike is only defined up to 180 degrees
        assert spherical_strike(plane) == pytest.approx(strike, abs=0.1)
    assert plane.top_m == pytest.approx(800)
    assert plane.bottom_m == pytest.approx(800 + 4500 * np.sin(np.radians(dip)))

    top_centre = coordinates.wgs_depth_to_nztm(
        plane.fault_coordinates_to_wgs_depth_coordinates(np.array([0.5, 0.0]))
    )
    header_point = coordinates.wgs_depth_to_nztm(np.array([-43.5, 172.5]))
    assert np.linalg.norm(top_centre[:2] - header_point) < 1.0  # metres

    # The centroid sits down dip of the header point by the projected half width.
    centroid = coordinates.wgs_depth_to_nztm(plane.centroid)
    offset = np.linalg.norm(centroid[:2] - header_point)
    assert offset == pytest.approx(2250 * np.cos(np.radians(dip)), abs=1.0)


def test_patch_centres_hang_from_dtop(tmp_path: Path):
    """The first row of patches is half a cell below dtop, centred on the header point."""
    stoch_filepath = tmp_path / "stoch_file"
    stoch_filepath.write_text(
        "1\n172.5 -43.5 3 2 2.0 2.0 150 30 90 1.0 0.0 1.0\n" + "1.0 " * 18
    )
    (patches,) = StochFile.from_file(stoch_filepath).patch_centres

    # (ny, nx, 3): the middle of the first row is one cell down dip of the header point.
    assert patches[:, :, 2] == pytest.approx(np.array([[1500.0] * 3, [2500.0] * 3]))
    top_row_middle = coordinates.wgs_depth_to_nztm(patches[0, 1])
    header_point = coordinates.wgs_depth_to_nztm(np.array([-43.5, 172.5]))
    assert np.linalg.norm(top_row_middle[:2] - header_point) == pytest.approx(
        1000 * np.cos(np.radians(30)), abs=1.0
    )


def test_stoch_file_invalid_planes(bad_header_file: Path):
    """Test handling of invalid number of planes."""
    # Create a temporary file with invalid n_planes value

    file_path = Path(bad_header_file)

    # Test that ValueError is raised
    with pytest.raises(
        parse_utils.ParseError, match="Expected positive integer number of planes"
    ):
        StochFile.from_file(file_path)


def _run_stoch_from_file(filename: Path, queue: multiprocessing.Queue) -> None:
    try:
        StochFile.from_file(filename)
        queue.put("returned")
    except parse_utils.ParseError as exc:
        queue.put(str(exc))


def test_stoch_file_truncated_raises_instead_of_hanging(truncated_stoch_file: Path):
    """A stoch file with a plane count larger than the data present should
    raise ParseError instead of hanging forever."""
    queue: multiprocessing.Queue = multiprocessing.Queue()
    process = multiprocessing.Process(
        target=_run_stoch_from_file, args=(truncated_stoch_file, queue)
    )
    process.start()
    process.join(timeout=5)
    still_running = process.is_alive()
    if still_running:
        process.terminate()
        process.join()
    assert not still_running, (
        "StochFile.from_file on truncated file: still running after 5s"
    )
    assert "Unexpected end of file" in queue.get()


def test_stoch_file_truncated_array_raises_parse_error(tmp_path: Path):
    """A stoch file truncated inside a plane's arrays should raise ParseError
    naming the array, rather than a bare reshape ValueError."""
    stoch_filepath = tmp_path / "truncated_array_stoch_file"
    stoch_filepath.write_text(
        "1\n"
        "174.5 -41.3 2 2 1.0 1.0 45 60 90 0.5 2.5 1.5\n"
        "1.0 2.0 3.0 4.0\n"
        "0.1 0.2 0.3 0.4\n"
        "0.01 0.02 0.03\n"
    )
    with pytest.raises(parse_utils.ParseError, match="Expected 4 values for trup"):
        StochFile.from_file(stoch_filepath)


def dump_and_reload(stoch_file: StochFile, tmp_path: Path) -> StochFile:
    """Dump a StochFile and read the result back in."""
    dumped = tmp_path / "dumped.stoch"
    with open(dumped, "w") as handle:
        stoch_file.dump(handle)
    return StochFile.from_file(dumped)


def assert_stoch_files_equal(left: StochFile, right: StochFile) -> None:
    """Assert two StochFile objects hold equivalent data."""
    assert len(left.data) == len(right.data)
    for left_plane, right_plane in zip(left.data, right.data):
        assert left_plane.header == right_plane.header
        assert left_plane.slip == pytest.approx(right_plane.slip, rel=1e-5)
        assert left_plane.rise == pytest.approx(right_plane.rise, rel=1e-5)
        assert left_plane.trup == pytest.approx(right_plane.trup, rel=1e-5)


@pytest.fixture
def simple_stoch() -> StochFile:
    """A single-plane StochFile built in memory."""
    header = StochHeader(174.5, -41.3, 3, 2, 1.0, 1.0, 45, 60, 90, 0.5, 2.5, 1.5)
    slip = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
    rise = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=np.float32)
    trup = np.array([[0.01, 0.02, 0.03], [0.04, 0.05, 0.06]], dtype=np.float32)
    return StochFile([StochPlane(header, slip, rise, trup)])


def test_dump_exact_format(simple_stoch: StochFile):
    """Test that dump writes the expected fixed-width columns."""
    handle = io.StringIO()
    simple_stoch.dump(handle)
    lines = handle.getvalue().split("\n")

    # One plane count line, two header lines, and 3 * ny data lines.
    assert lines[-1] == ""  # trailing newline
    assert len(lines) == 1 + 1 + 2 + 3 * 2

    assert lines[0] == "1"
    assert lines[1] == "  174.5000   -41.3000     3     2     1.00     1.00"
    assert lines[2] == "  45   60   90     0.50     2.50     1.50"
    assert lines[3] == "  1.00000e+00  2.00000e+00  3.00000e+00"
    assert lines[4] == "  4.00000e+00  5.00000e+00  6.00000e+00"
    assert lines[5] == "  1.00000e-01  2.00000e-01  3.00000e-01"
    assert lines[6] == "  4.00000e-01  5.00000e-01  6.00000e-01"
    assert lines[7] == "  1.00000e-02  2.00000e-02  3.00000e-02"
    assert lines[8] == "  4.00000e-02  5.00000e-02  6.00000e-02"


def test_dump_round_trip_in_memory(simple_stoch: StochFile, tmp_path: Path):
    """Test that dumping and re-reading an in-memory StochFile is lossless."""
    assert_stoch_files_equal(simple_stoch, dump_and_reload(simple_stoch, tmp_path))


def test_dump_round_trip(sample_stoch_file: Path, tmp_path: Path):
    """Test that a parsed stoch file survives a dump/read round trip."""
    stoch_file = StochFile.from_file(sample_stoch_file)
    assert_stoch_files_equal(stoch_file, dump_and_reload(stoch_file, tmp_path))


def test_dump_round_trip_multi_plane(
    sample_stoch_file_multi_plane: Path, tmp_path: Path
):
    """Test that a multi-plane stoch file survives a dump/read round trip."""
    stoch_file = StochFile.from_file(sample_stoch_file_multi_plane)
    reloaded = dump_and_reload(stoch_file, tmp_path)
    assert len(reloaded.data) == 2
    assert_stoch_files_equal(stoch_file, reloaded)


def test_dump_round_trip_real_world(tmp_path: Path):
    """Test that the real-world stoch file survives a dump/read round trip."""
    stoch_file = StochFile.from_file(STOCH_PATH)
    reloaded = dump_and_reload(stoch_file, tmp_path)
    assert_stoch_files_equal(stoch_file, reloaded)
    # Planes have differing dimensions, so check the shapes are preserved too.
    assert [(plane.header.ny, plane.header.nx) for plane in reloaded.data] == [
        slip.shape for slip in reloaded.slip
    ]


def test_dump_is_idempotent(tmp_path: Path):
    """Test that dumping an already-dumped file produces identical output."""
    stoch_file = StochFile.from_file(STOCH_PATH)
    first = io.StringIO()
    stoch_file.dump(first)
    second = io.StringIO()
    dump_and_reload(stoch_file, tmp_path).dump(second)
    assert first.getvalue() == second.getvalue()


def test_dump_negative_values_remain_separated(tmp_path: Path):
    """Test that negative array values do not run their columns together."""
    header = StochHeader(174.5, -41.3, 2, 1, 1.0, 1.0, 45, 60, 90, 0.5, 2.5, 1.5)
    negative = np.array([[-1.5, -2.5]], dtype=np.float32)
    stoch_file = StochFile([StochPlane(header, negative, negative, negative)])

    handle = io.StringIO()
    stoch_file.dump(handle)
    assert " -1.50000e+00 -2.50000e+00" in handle.getvalue()

    assert_stoch_files_equal(stoch_file, dump_and_reload(stoch_file, tmp_path))


def test_dump_sentinel_hypocentre_values(tmp_path: Path):
    """Test that the -999 hypocentre sentinels survive a round trip."""
    header = StochHeader(
        172.1255, -43.5728, 2, 1, 2.0, 2.0, 35, 70, 39, 0.97, -999.0, -999.0
    )
    data = np.array([[1.0, 2.0]], dtype=np.float32)
    stoch_file = StochFile([StochPlane(header, data, data, data)])

    reloaded = dump_and_reload(stoch_file, tmp_path)
    assert reloaded.data[0].header.shypo == -999.0
    assert reloaded.data[0].header.dhypo == -999.0
    assert_stoch_files_equal(stoch_file, reloaded)


def test_dump_plane_count_matches_data(sample_stoch_file_multi_plane: Path):
    """Test that the plane count written matches the number of planes dumped."""
    stoch_file = StochFile.from_file(sample_stoch_file_multi_plane)
    handle = io.StringIO()
    stoch_file.dump(handle)
    lines = handle.getvalue().splitlines()
    assert int(lines[0]) == len(stoch_file.data)
    expected_lines = 1 + sum(2 + 3 * plane.header.ny for plane in stoch_file.data)
    assert len(lines) == expected_lines


HEADER_FIELDS = [
    ("longitude", "float"),
    ("latitude", "float"),
    ("nx", "int"),
    ("ny", "int"),
    ("dx", "float"),
    ("dy", "float"),
    ("strike", "int"),
    ("dip", "int"),
    ("average_rake", "int"),
    ("dtop", "float"),
    ("shypo", "float"),
    ("dhypo", "float"),
]
HEADER_VALUES = [
    "174.5",
    "-41.3",
    "10",
    "5",
    "1.0",
    "1.0",
    "45",
    "60",
    "90",
    "0.5",
    "2.5",
    "1.5",
]


@pytest.mark.parametrize("index", range(len(HEADER_FIELDS)))
def test_read_stoch_header_truncated_names_missing_field(index: int):
    """A header cut short reports exactly which field was missing."""
    label, _ = HEADER_FIELDS[index]
    handle = io.StringIO(" ".join(HEADER_VALUES[:index]))
    with pytest.raises(parse_utils.ParseError) as excinfo:
        _read_stoch_header(handle)
    assert str(excinfo.value) == f"Unexpected end of file while reading {label}"


@pytest.mark.parametrize("index", range(len(HEADER_FIELDS)))
def test_read_stoch_header_malformed_names_bad_field(index: int):
    """A non-numeric header value reports the field name and offending token."""
    label, kind = HEADER_FIELDS[index]
    values = list(HEADER_VALUES)
    values[index] = "oops"
    handle = io.StringIO(" ".join(values))
    with pytest.raises(parse_utils.ParseError) as excinfo:
        _read_stoch_header(handle)
    assert str(excinfo.value) == f'Expecting {kind} ({label}), got: "oops"'


def test_read_stoch_header_rejects_float_for_int_field():
    """Integer header fields (e.g. nx) do not accept fractional values."""
    values = list(HEADER_VALUES)
    values[2] = "10.5"
    with pytest.raises(
        parse_utils.ParseError, match=r'Expecting int \(nx\), got: "10.5"'
    ):
        _read_stoch_header(io.StringIO(" ".join(values)))


def test_dump_empty_stoch_file_raises():
    """Dumping a StochFile with no planes is refused and writes nothing."""
    handle = io.StringIO()
    with pytest.raises(ValueError) as excinfo:
        StochFile([]).dump(handle)
    assert str(excinfo.value) == "Cannot dump empty stoch file"
    assert handle.getvalue() == ""


def test_arrays_are_read_as_float32(sample_stoch_file: Path):
    """Slip, rise and trup arrays are float32, matching the FloatArray2D alias."""
    (plane,) = StochFile.from_file(sample_stoch_file).data
    for array in (plane.slip, plane.rise, plane.trup):
        assert array.dtype == np.float32
    # Values are stored at single precision, not double.
    assert plane.rise[0, 0] == np.float32(0.1)
    assert float(plane.rise[0, 0]) != 0.1


@pytest.mark.parametrize(
    "contents, message",
    [
        ("", "Unexpected end of file while reading n_planes"),
        ("many", 'Expecting int (n_planes), got: "many"'),
        ("2.5", 'Expecting int (n_planes), got: "2.5"'),
        ("0", "Expected positive integer number of planes, received: 0."),
        ("-1", "Expected positive integer number of planes, received: -1."),
    ],
)
def test_stoch_file_invalid_plane_count(tmp_path: Path, contents: str, message: str):
    """A missing, non-integer or non-positive plane count is rejected by name."""
    stoch_filepath = tmp_path / "bad_count.stoch"
    stoch_filepath.write_text(contents)
    with pytest.raises(parse_utils.ParseError) as excinfo:
        StochFile.from_file(stoch_filepath)
    assert str(excinfo.value) == message


@pytest.mark.parametrize(
    "arrays, message",
    [
        ("1.0 2.0 3.0", "Expected 4 values for slip, got 3"),
        ("1.0 2.0 3.0 4.0 0.1 0.2", "Expected 4 values for rise, got 2"),
        ("1.0 2.0 3.0 4.0 0.1 0.2 0.3 0.4", "Expected 4 values for trup, got 0"),
    ],
)
def test_truncated_array_names_the_array(tmp_path: Path, arrays: str, message: str):
    """A plane truncated inside an array reports which array and how many values."""
    stoch_filepath = tmp_path / "truncated.stoch"
    stoch_filepath.write_text(
        "1\n174.5 -41.3 2 2 1.0 1.0 45 60 90 0.5 2.5 1.5\n" + arrays
    )
    with pytest.raises(parse_utils.ParseError) as excinfo:
        StochFile.from_file(stoch_filepath)
    assert str(excinfo.value) == message


@pytest.mark.parametrize("strike", [0, 45, 150, 255, 303])
def test_plane_trace_follows_great_circle_to_its_end(strike: int):
    """The trace's NZTM heading is that of the great circle from the top-centre
    to the end of the trace (half the plane length away along strike).

    A long plane far from the NZTM central meridian makes the heading depend
    measurably on the distance used for the great-circle correction.
    """
    header = StochHeader(166.5, -46.5, 400, 3, 1.0, 2.0, strike, 45, 90, 0.5, 0, 0)
    plane = _plane_from_header(header)

    top_centre = np.array([header.latitude, header.longitude])
    trace_end = np.array(geo.ll_shift(*top_centre, 200.0, strike))
    expected = coordinates.wgs_depth_to_nztm(trace_end) - coordinates.wgs_depth_to_nztm(
        top_centre
    )
    expected_heading = np.degrees(np.arctan2(expected[1], expected[0]))

    trace = plane.bounds[1, :2] - plane.bounds[0, :2]
    heading = np.degrees(np.arctan2(trace[1], trace[0]))
    assert (heading - expected_heading + 180) % 360 - 180 == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("strike", [0, 45, 150, 255, 303, 350])
def test_plane_dips_perpendicular_to_strike(strike: int):
    """The down-dip edge is at right angles to the trace, on the right of strike."""
    header = StochHeader(166.5, -46.5, 20, 3, 1.0, 2.0, strike, 45, 90, 0.5, 0, 0)
    plane = _plane_from_header(header)
    corners = plane.bounds
    along = corners[1, :2] - corners[0, :2]
    down = corners[3, :2] - corners[0, :2]
    cos_angle = np.dot(along, down) / (np.linalg.norm(along) * np.linalg.norm(down))
    assert cos_angle == pytest.approx(0, abs=1e-9)
    # Right-hand rule: dip direction is strike + 90, i.e. a clockwise turn in
    # (northing, easting) coordinates.
    assert along[0] * down[1] - along[1] * down[0] > 0
    # The projected width is the full down-dip width times cos(dip).
    assert np.linalg.norm(down) == pytest.approx(6000 * np.cos(np.radians(45)))
