"""Published CubiCasa5K test F1s of floor-plan reconstruction methods (official protocol)."""

# Raster2Seq (arXiv 2602.09016 v3), Table 1, CubiCasa5K block: Room, Corner, Angle (geometry),
# Room semantic, Window & door; None = not reported. Literature checked 16 Dec 2026: no later
# method reports a higher Room F1 under this protocol
SOURCE = "Raster2Seq, arXiv 2602.09016 v3, Table 1"
METRICS = ("room_f1", "corner_f1", "angle_f1", "room_sem_f1", "window_door_f1")
CUBICASA5K = {
    "HEAT": (78.2, 53.7, 32.3, None, None),
    "PolyRoom": (54.1, 37.1, 23.0, None, None),
    "FRI-Net": (77.1, 50.8, 38.0, None, None),
    "RoomFormer": (83.5, 55.5, 34.1, 63.0, 78.5),
    "Raster2Seq": (88.7, 59.4, 37.4, 63.8, 77.8),
}


def table():
    """Method -> {metric: F1 or None} of CUBICASA5K."""
    return {name: dict(zip(METRICS, row, strict=True)) for name, row in CUBICASA5K.items()}


def best(metric):
    """(method, F1) of the best published value of one metric."""
    rows = [(name, row[metric]) for name, row in table().items() if row[metric] is not None]
    return max(rows, key=lambda item: item[1])
