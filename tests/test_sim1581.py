"""The 1581 under the host stand-ins: SimCBM, DOS-level fast peers and SRQ writes."""

from jennings.assembler import Assembler
from jennings.devices.mpu6502 import MPU

from nybulah.opencbm import IEC_CLOCK, IEC_DATA, IEC_SRQ
from nybulah.sim import Bus, IdleFastDrive, dos_call, make
from nybulah.simhost import SimCBM


def assemble(org, *lines):
    """jennings-assembled code at org; "lbl:" lines define labels for later branches."""
    asm, out, labels = Assembler(MPU()), bytearray(), {}
    for line in lines:
        if line.endswith(":"):
            labels[line[:-1]] = org + len(out)
            continue
        for name, at in labels.items():
            line = line.replace(name, f"${at:04x}")
        out += bytes(asm.assemble(line, org + len(out)))
    return bytes(out)


def test_simcbm_identifies_a_1581_and_peers_track_the_fast_host_flag():
    bus = Bus()
    cbm = SimCBM(make("1581", unit=9), dev=9, bus=bus)
    peer = IdleFastDrive(bus)
    assert cbm.identify(9) == (3, "1581")
    assert cbm.status(9) == "73,COPYRIGHT CBM DOS V10 1581,00,00"
    for k in range(8):
        assert not peer.fast_host
        cbm.iec_set(IEC_SRQ)
        cbm.iec_release(IEC_SRQ)
        assert peer.count == (k + 1) % 8
    assert peer.fast_host
    cbm.upload(9, 0x500, b"\x60")
    assert not peer.fast_host
    for _ in range(8):
        cbm.iec_set(IEC_SRQ)
        cbm.iec_release(IEC_SRQ)
    cbm.download(9, 0x500, 1)
    assert not peer.fast_host


def test_bus_waits_for_a_line_state_on_its_edges_and_rise():
    """wait stops once a line reads the state: at the drive's edge or when the
    host's release has risen; a halted drive runs nothing, a quiet line runs out."""
    drive = make("1581", unit=9, rise_us=1.0)
    bus = Bus([drive])
    drive.write(
        0x300,
        assemble(
            0x300,
            "ldx #$40",
            "w:",
            "dex",
            "bne w",
            "lda #$18",
            "sta $4001",
            "l:",
            "jmp l",
        ),
    )
    drive.run(8)
    bus.set_host(IEC_DATA)
    assert bus.wait(IEC_CLOCK, True, 100) == ("halted", 0)
    dos_call(drive, 0x300)
    bus.set_host(0)
    assert bus.lines() & IEC_DATA
    why, n = bus.wait(IEC_DATA, False, 1000)
    assert why == "reached" and 0 < n < 16 and not bus.lines() & IEC_DATA
    why, n = bus.wait(IEC_CLOCK, True, 10_000)
    assert why == "reached" and 0x40 * 5 < n < 0x40 * 5 + 32 and bus.lines() & IEC_CLOCK
    why, n = bus.wait(IEC_DATA, True, 500)
    assert why == "limit" and 500 <= n < 510


RECEIVE = assemble(
    0x300,
    "lda #$01",
    "sta $400e",
    "lda $400c",
    "lda $400d",
    "go:",
    "lda $4001",
    "lsr a",
    "bcc go",
    "lda #$18",
    "sta $4001",
    "ldy #$00",
    "next:",
    "lda #$08",
    "wait:",
    "bit $400d",
    "beq wait",
    "lda $400c",
    "sta $0500,y",
    "iny",
    "cpy #$10",
    "bne next",
    "lda #$10",
    "sta $4001",
    "rts",
)


def test_srq_write_to_a_timed_1581_with_fast_peers():
    from nybulah import simsrq

    cbm = simsrq.make(model="1581", dev=9, fast_peers=2)
    drive, peers = cbm.drive, cbm.bus.peers
    assert drive.model == "1581" and drive.hz == 2_000_000
    drive.write(0x300, RECEIVE)
    dos_call(drive, 0x300)
    data = bytes(range(0x30, 0x40))
    cbm.srq2_write(data)
    cbm.settle()
    assert drive.read(0x500, 16) == data
    assert all(p.fast_host for p in peers)
    cbm.command(9, b"M-E\x00\x03")
    assert not any(p.fast_host for p in peers)
