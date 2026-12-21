# Features

## Transports

Nybulah uses the xumer host library and full adapter firmware. The drive
model selects the transport. Each uses a 16-bit block check and retry.

| drive | transport | lines |
|---|---|---|
| 1541 | s3 (burst X) | CLK and DATA |
| 1571, 1581 | s4 (fast serial and streaming) | SRQ and DATA |

Legacy S1, S2 and per-byte X remain available in transport simulations.
See the [hardware checklist](hardware.md#xumer-validation-checklist) for
setup and qualification.

## Raw capture

On a 1541, and for writes and RAM capture passes on a 1571, the drive
captures a track into an 8 KB RAM expansion (found automatically) and the
host fetches it. A 1571 streams whole revolutions in real
time through s4 with no RAM expansion, so D64/D71 reads need none
([disk.md](disk.md#capture-passes)).

## Telemetry

Sync lengths come from per-byte arrival times, bounded per sync; no byte is
lost for any sync length. Revolution time comes from the 1571 index sensor
or from the track's own repetition ([disk.md](disk.md#capture-passes)).

## Head location

A 1541 is located from sector headers or DOS's track; bumping needs
`--allow-bump`. A 1571 is homed on its track 00 sensor by the DOS rule and
is never bumped ([disk.md](disk.md#head-location)). A 1581 is homed by a WD
Restore bounded to the estimated cylinder and confirmed by TR00
([protocol.md](protocol.md#homing-and-seeks)).

## Disk operations

Read D64 on both drives and D71 on a 1571, with error bytes and retries that
merge the best read of each sector. Write D64/D71, verifying every track by
re-capture. Read raw G64/G71 images, and write any raw image fitted to the
drive's measured revolution, optionally from the index on a 1571. `--archive` keeps every raw capture so images can be re-derived
([disk.md](disk.md#disk-operations)).

## Analysis

Vectorised GCR codec; sector decode with D64 error codes; revolution
detection with a significance test (segment shifts checked against sector
headers for byte-ready captures, FFT autocorrelation for continuous streams);
killer and unformatted track classes; index alignment; GCR fault
classification ([analysis.md](analysis.md)). Track scenarios found in
preserved images, and how each is handled, are in
[scenarios.md](scenarios.md).

## Disk map

Every revolution of every track is classified against clean-DOS statistics,
with stable, weak and capture-fault regions told apart
([analysis.md](analysis.md#disk-map)).

![Disk map of a synthetic disk](img/diskmap.apng)

A synthetic disk (`tools/diskmap_example.py`) over four revolutions: grey is
standard DOS content, hatched regions change between revolutions, outlines
are capture faults ([static view](img/diskmap.png)).

## Flux view

The disk as an image of its flux: transitions per cell as lightness, cell
length as hue, revolution-to-revolution variance as lost colour, inferred
no-flux as dots; interval histograms, timing eye and drift; per-revolution
APNG and a zoomable HTML viewer down to single transitions
([analysis.md](analysis.md#flux-view)).

![Flux view of a synthetic disk](img/fluxview.png)

A synthetic flux image (`tools/diskmap_example.py`): a speed wobble on track
1, a long sync, a no-flux gap, a half-written faster zone (blue), a killer
track (white), crosstalk on half track 20.5.

## 1581

ID lists with timing, sector reads with status, Read Track, and Write
Track/Write Sector, streamed through the 8520 shift register (s4)
or through the track cache RAM. An MFM layer decodes marks, CRCs and
layouts and maps CRC errors, deleted data, odd sizes, duplicate or missing
IDs and unstable bytes
([protocol.md](protocol.md#1581-capture-and-streaming-drivemfms-drivemfmstreams),
[analysis.md](analysis.md#mfm-tracks-nybulahanalysismfm),
[hardware.md](hardware.md#1581)).

## Formats

Read and write NIB, NB2, NBZ, G64, G71, P64, SCP, KryoFlux, D64 and D81;
1581 captures also export to IMD. Flux is decoded through a 1541
read-circuit model. Conversion to G64, G71, D64 and P64 keeps every track
([formats.md](formats.md)).

## Hardware probes

`hwcheck` (identify drives, probe RAM, bench transports), `homeprobe` (1571
track 00 sensor and homing plan), `streamprobe` (one streamed track),
`syncprobe` (one track streamed and its syncs timed by the sensor pass),
`ramcheck` (RAM captures against a stream), `ramtest` (drive RAM march and link
transfer test), `ramprobe` and `bench`
([hardware.md](hardware.md)). `nybulah <command> --help` lists the options.

## Drive code export

`nybulah drivecode --out DIR` writes the drive programs another host needs to
run the burst X monitor (1541), the SRQ monitors (1571, 1581), the 1571 clock
switch and the SRQ streams with their head and motor helpers, and a
`manifest.json`. Each manifest entry gives the file, its SHA-256, size, model,
transport, clocks (MHz), purpose (`monitor`, `clock`, `prep`, `stream`), load
and entry addresses, the routines a J may call (`entries`), the drive address
of each file segment (`segments`) and of each parameter byte (`params`).
