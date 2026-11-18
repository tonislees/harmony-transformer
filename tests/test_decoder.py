from shm.decoder import write_musicxml

def test_write_file(tmp_path):
    out = tmp_path / "x.musicxml"
    write_musicxml([(0, 0, 0, 60, 4), (1, 0, 0, 48, 8)], out)
    assert out.exists()
