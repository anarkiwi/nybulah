# Copying a Vorpal disk in emulation

The emulated half of [issue 69](https://github.com/anarkiwi/nybulah/issues/69):
*California Games* side 1 (Epyx, 1987, NTSC), Vorpal, copied with nybulah's raw
read and write paths on simulated 1541s with the 8 KB expansion
(`nybulah.emucopy`, [disk.md](disk.md#emulated-copy)) and booted in VICE 3.10
with true drive emulation (`tools/vice_boot.py`, [vice.md](vice.md)). No disk or
ROM bytes are in the repository; the images are cached in a gitignored
directory.

## References

All three come from the C64 Preservation Project's 10th Anniversary
Collection on archive.org.

| image | sha1 | boots in VICE |
|---|---|---|
| G64 `california_games_s1[epyx_1987](ntsc)` | `fd9354613dc77c789ac8002705f18f41e3f7206e` | no: the loader spins on track 32 |
| NBZ `vorpal_newer/california_games_s1[epyx_1987](ntsc)`, converted by `nybulah convert` | `86d40e84abc7e0bd0d9a479fa719fbe8c5d98fa4` | no: title picture, then the loader spins on track 2 |
| NBZ `vorpal_newer/california_games_s1[epyx_1987](ntsc)(patched)`, converted | `3b12e580d319566966f126a1fcc3543f8042b655` | yes: main menu |

The format, from the loader running in drive RAM: every track but 18 holds
fixed-size blocks, each led by a run of eight ones (not a sync) and identified
by an id in its last bytes. Four blocks make a group behind a sync of 14 to
24 ones; a track holds 47, 41, 39 or 37 block slots by zone. The loader reads
every other block and decides from the id's parity whether to skip one, so
it can find a block only if each id it passes reads as written.

- **G64.** Every track is cut to exactly the nominal capacity (7692, 7142,
  6596, 6250 bytes). The original tracks are about 1% longer, so the cut
  loses the end of the last block before the write splice. On 25 of 34
  tracks some block no longer reads, block 0 on 18 of them. The loader on track 32 wants block 2,
  reads the damaged block's id as 14 and, from its parity, skips past block
  2 on every turn. Both VICE and the loader's own block reader on
  `nybulah.sim` (`tools/loader_blocks.py` on a drive RAM dump) agree.
- **NBZ.** Tracks are whole, but tracks 2 to 16 were captured with no
  syncs. Each of them, and track 5, holds one block whose id does not read
  (track 2: block 19, read as 4). The loader finishes its first stage and then spins on track 2.
- **Patched NBZ.** The collection does not say what was patched. The
  Vorpal format and its loader are intact: the game loads every file
  through the block reader above, so a copy that loses blocks does not boot.
  Whether the original protection check still runs is not known, so this
  shows a faithful copy of the format, not that the check is defeated.

## Track lengths and the write

The patched image's tracks are 7757 to 7766 bytes at density 3 (nominal
7692), 7203 to 7209 at density 2, 6723 to 6726 at density 1 and 6301 to
6308 at density 0: about 0.9% over nominal throughout, as if mastered near
297 rpm. Vorpal tracks have no gaps and few, short syncs, so `fit_track`
cannot shorten them. Two limits follow for a 1541 write:

- **Speed.** At 300 rpm, less the default 2% tolerance, density 3 holds
  7538 bytes. The drive must be slowed until each track fits.
- **RAM.** The write stream covers a revolution `--tolerance` fast and must
  fit 31 pages (7936 bytes). With 2% tolerance no speed satisfies both at
  density 3; with 0.4% the window is about 292 to 296 rpm.

The write leaves the difference between the drive's revolution and the
track as filler at the splice. `write` now starts each track at its longest
sync (`sync_first`), so the filler lands in the gap before it. The loader
tolerates little filler: a G64 of the capture with 12 filler bytes per track
before the longest sync boots to the menu, and one with 40 bytes spins on
track 32, as the G64 reference does. `nybulah.emucopy` therefore writes on a
blank spinning at `fit_rpm` with 0.1% tolerance (296.6 rpm here); the
simulated spindle does not wander.

## Capture

`read` keeps up to three captures per track; none of a Vorpal track's is
clean, so all three are taken. The RAM capture misses some 16- to 19-one
syncs: their latched ones stay in the bytes as seven to nine ones of data
and the sync is lost. A capture that missed a sync kept on tracks 3, 9, 13
and 15 left the loader spinning in its second stage, with the same text
screen in VICE as a copy written from it. `read` and `load` of a capture
directory now keep, per track, only the captures whose revolution holds the
most syncs (`formats.image.most_synced`). After that, 34 of 35 tracks match
the reference bit for bit (rotation free, syncs cut to ten ones); on track
9 every capture misses two of thirteen syncs. That capture boots to the
menu.

## Result

| step | result |
|---|---|
| capture vs reference | 34 tracks exact, track 9 two syncs missed (`loose` 0) |
| write | all 35 tracks verified on the first attempt, none trimmed |
| copy vs capture | 35 tracks hold the capture whole, plus 112 to 200 bits of filler |
| boot, reference | main menu |
| boot, copy, twice from cold | main menu both times, screens identical to the reference's |

To repeat:

```sh
python -m nybulah.emucopy cg-s1-patched.nbz out/
NYBULAH_VORPAL_G64=cg-s1-patched.nbz NYBULAH_VICE_IMAGE=nybulah:test-vice \
  NYBULAH_VICE_WORKDIR=artifacts/boot python -m pytest tests/test_emucopy.py -k vorpal
```

## For the hardware test

- A real 1541 copy of these tracks needs the drive slowed to about 296 rpm
  and a `--tolerance` near its measured speed wander, and the splice filler
  must stay within what the loader tolerates. No current write policy
  absorbs the speed error in a sync; this is listed in
  [comparison.md](comparison.md#gaps).
- The capture's missed syncs are the first thing to check against the
  reference on hardware: compare `orig.g64` with `nybulah.emucopy.compare`
  and look for tracks where only `loose` is zero.
- The unpatched images cannot serve as the boot reference.
