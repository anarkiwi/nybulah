# Hardware check

`nybulah.hwcheck` runs every hardware step in one session so a single run
answers everything: per drive it identifies the model, probes for expansion
RAM (`nybulah.ramprobe`), benchmarks the monitor transport at the start of
the first unaliased RAM run (`nybulah.bench`, 8192 bytes, 2 repetitions)
and cross-checks the written pattern through M-R (alias check).

Each step is isolated: on any failure the host releases its IEC lines,
pulses RESET (twice if the drive stays silent) and waits for the drive's
status channel with the readiness waits of [bus sessions](#bus-sessions)
before moving on. Records stream as JSON lines to
`artifacts/hwcheck-<timestamp>.jsonl`; the last line is the summary.

## Flashing the ZoomFloppy firmware

Use the [xumer build and recovery instructions](https://github.com/anarkiwi/xumer/blob/cdaa89c57ca075a1ff4506a6c408b24fad95374d/docs/build.md)
at the Git revision pinned in pyproject.toml. Install its host package,
Git and libusb 1.0. Run `xumer udev` to inspect the rule and
`xumer udev --install` as root to install it. Keep the known-good
firmware and DFU recovery procedure available. Use matching minimal and
full images and perform the verification stages in order. The full image
is installed with `xumer flash artifacts/firmware/full.hex`.

## Xumer validation checklist

Pending physical verification. The device numbers below assume a 1571 at
8, a 1581 at 9 and a 1541 at 10. Check the mapping before any write.
Keep the xumer JSONL and USB recordings, the manifest and the nybulah
logs under `artifacts/`. Record both commit IDs, firmware build ID, drive
ROMs, RAM expansions, disk IDs and results here.

After stages 0–2 pass on the same build, regenerate the export. Clock
programs now declare `target_mhz` in addition to their supported clocks.

```sh
nybulah drivecode --out artifacts/dc
xumer verify --stage 3 --hex artifacts/firmware/full.hex --drives 8,9,10 --drive-code artifacts/dc
nybulah bus reset "wait 8 9 10" "identify 8 9 10"
nybulah hwcheck --devs 8 9 10 --fast --disk
nybulah streamprobe --dev 8 --save artifacts/1571.npz
nybulah syncprobe --dev 8 --save artifacts/sync.npz
nybulah streamprobe --dev 9 --save artifacts/1581.npz
```

Each CLI invocation opens a new session. If a drive has an unrecognized
ROM and its power-up banner has already been read, wait until all drives
are idle and run `nybulah bus reset` immediately before the next command.
This resets every drive on the bus and makes the DOS 73 banner available
for identification. Repeat before each separate command on such drives.

Check monitor startup, R/W/J/Q, idle watchdog recovery and the 1571
clock switch both ways. Run the RAM, homing and capture checks below.
Use known DOS media for D64, D71 and D81 reads. For each format write
only to expendable media, re-read and compare data and error tables.
Retain the older monitors until all three models pass.

For [the Vorpal test](https://github.com/anarkiwi/nybulah/issues/69),
verify the exact title and release against a preservation reference.
Boot the unprotected control first. Capture the write-protected original
to G64 with `--archive`, compare each track with the reference and remove
the original. Write and verify on a tested blank using an expanded drive,
recapture and compare the copy, then cold-boot it twice on a stock system.
Keep images private and record the first protection check reached. The
emulated run, the reference images and what the write needs on hardware
(a slowed drive, little splice filler) are in [vorpal.md](vorpal.md).

### Rehearsal on emulated drives

`nybulah.rehearse` runs the checklist above, before hardware time, on
vagrant-moses drives running their DOS ROMs (fetched by vagrant-moses into
its cache, never committed): a 1571 at 8, a 1581 at 9 and a 1541 at 10, the
1571 and 1541 with the expansion RAM listed under
[expected results](#expected-results) (`--expanded 10` leaves the 1571
stock), on one bus behind xumer's simulated adapter
(`nybulah.emurig`). Standard IEC follows xumer's step list on the wires
(`xumer.emubus`); the XB and SRQ transports run nybulah's timed host programs
(`nybulah.simx`, `nybulah.simsrq`) against the drive code. Each item drives
the nybulah command line and prints one JSON record: `passed`, `failed` with
the error, or `not emulatable` with the reason.

```sh
python -m nybulah.rehearse --workdir scratch/rehearsal            # every item
python -m nybulah.rehearse --workdir scratch/rehearsal monitor-10 d64
NYBULAH_REHEARSAL=1 python -m pytest tests/test_rehearse.py -m rehearsal
```

Items: `format-10`, `format-8`, `format-9` (DOS `N` through `bus command`),
`bus` (`reset`, `wait`, `identify`), `hwcheck-8/9/10`, `streamprobe-8`,
`syncprobe-8`, `streamprobe-9`, `monitor-8/9/10` (start, R/W/J/Q, the 1571
clock switch both ways), `chunk13` (no memory-read is sent with a count of
13) and `d64`, `d71`, `d81` (read a known disk, write a random image to a
blank one, re-read, compare data and error tables).

Differences from the hardware run:

- vagrant-moses times a host program against the first drive of its bus,
  and a drive that does not lead it misses host edges. Each item therefore
  runs on a bus led by the drive it times, so `hwcheck` runs once per device.
  A new leader means a new bus: the drives start cold with their disks, and
  a 1541 or 1571 keeps its head, stepper phase and DOS track (`$22`).
- The emulated 1581 leaves DOS a few seconds after `N` reports `00` and
  holds DATA, so `format-9` is not emulatable; the next rig starts it cold.
- The emulated 1571 never shows byte ready on VIA1 PA7, so `U0>M1` hangs
  DOS 3.0; the 1571 is formatted single-sided and the D71 items use
  images placed on the emulated disk.

## Bus sessions

All multi-step hardware work goes through `nybulah bus` or one nybulah
process (`hwcheck`, `read`, ...), never a chain of containers such as one
`docker run ... cbmctrl` per step with `sleep`s between them. Each container
opens and closes the adapter, a sleep only guesses when a drive is ready, and
a killed container leaves the adapter mid-transaction.

`nybulah bus` opens the adapter once and runs its steps in order:

| step | does |
|---|---|
| `reset` | pulse RESET, watch until no drive holds CLK or DATA |
| `wait DEV...` | wait until each drive's DOS answers its error channel |
| `status DEV...` | read the error channel |
| `command DEV "CMD"` | send a DOS command; done when its status reads back |
| `dir DEV` | list the directory |
| `identify DEV...` | model (`ramprobe.identify_model`) |
| `detect` | model of every drive answering on 8-30 |

Steps come from `--script FILE` (one a line, `#` comments) and then the
command line. `--reset-first` starts with `reset`; the end check
(`--no-end-check` turns it off) reads the status of every drive the script
touched. Each step prints one JSON line (`step`, `dev`, `result`, `status`,
`seconds`, and `files`, `model` or `devices`); a summary with every drive's
final status ends the run, and the exit status is 1 unless all steps
succeeded. A DOS status of 20 or more (other than 73) is a `dos-error`.

Examples:

```sh
# drive check after a power cycle
nybulah bus --reset-first "wait 8 9 10" "identify 8 9 10"
# 1571 mode, then a directory listing
nybulah bus 'command 8 "U0>M1"' "dir 8"
# reset and wait on all drives
nybulah bus reset "wait 8 9 10"
```

### Settle detection

The tool watches the bus settle instead of guessing how long a boot takes.

- **Lines.** During RESET and the power-on diagnostic, a 1541's or 1571's
  VIA1 port B is an input and its 7406 inverters assert CLK and DATA (the
  OpenCBM xum1541 firmware, `xum1541/iec.c` `iec_reset`, sees a 1541 grab DATA
  25 ms after RESET). After a reset the host releases its lines and waits,
  asserting nothing, until no device holds CLK or DATA. It waits on the adapter
  (`cbm_iec_wait`, bounded by the adapter's I/O timeout) rather than polling,
  and samples the lines after each wait; every change of line state goes into
  the reset's timeline.
- **Quiet window.** The stock ROMs release the lines once and do not take
  them back before idle: the 1541 and 1571 release them when `dskint` sets up
  the serial port after the diagnostic (`pb` 0, `ddrb1`), and the 1581 sets
  its port before its diagnostic with CLK and DATA released (`init_prt_pb`
  `%11010101`, `iodef.src`). So the derived quiet window is zero: the first
  sample with both lines released means the bus has settled. JiffyDOS's source
  is not published, so its boot cannot be checked. Instead the tool times
  every release a drive takes back (released, then held again) and from then
  on calls the bus settled only after the lines have stayed released for the
  longest such gap. A drive that takes the lines back for the first time after
  the tool has started a transaction cannot be foreseen; the timeline shows it.
- **Readiness proof.** Each drive is then confirmed by its error channel. A
  busy DOS acknowledges ATN in hardware (ATNA) but serves it only from its
  idle loop: `atnirq` only sets `atnpnd` and `idle` calls `atnsrv`, while
  `watjob` does not (1541 `seratn.src`, `idlesf.src`, `jobssf.src`); the 1581's
  IRQ likewise only flags ATN (`irq.src`). The adapter waits on that
  transaction, and its return is the proof. The lines are sampled again
  before every transaction; none starts while one is held.
- **Never abandon a transaction.** Limits only stop the tool from starting a
  new transaction. Each transaction gets the adapter I/O timeout its kind can
  legitimately need: a readiness probe the outer limit (below); a DOS command
  and its status `--command-seconds` (the adapter default,
  `XUM1541_IO_TIMEOUT_MS`, 30 s; validating a full disk can take longer); the
  status after `UJ` or `U:` the outer limit. Only a drive past those bounds is
  given up on.
- **Pairing.** Xumer handles the DOS channels. A raw command pairs LISTEN
  with UNLISTEN before reading the status.

### Outer limit

The outer limit only triggers a report. It is the longest boot derived from
the ROMs: the adapter's RESET hold (100 ms, `iec_reset`), the slowest DOS
power-on diagnostic, and a stock 1581's boot file search, 28.64 s in all
(`bus.OUTER_S`; `--boot-seconds` replaces it). If CLK or DATA is still held
then, the tool does nothing more to the bus: no ATN, no reset, no release. It
reports the line history (the transitions seen, which lines are held and for
how long) and that a drive is holding the bus and needs a power cycle, and
ends the run. A host that gives up mid-boot and then acts on the bus can hang
a drive, so giving up never means going on.

The diagnostic is the same code in each ROM (1541 `dskintsf.src` in
`DOS_1541_05`, 1571 `dskintsf.src`, 1581 `dskint.src`): a zero page count test
(730 880 cycles), a ROM checksum (2 569 cycles a page) and a RAM pattern test
(15 378 cycles a page), counted from each loop's instruction cycles
(`bus.diagnostic_cycles`):

| model | ROM pages | RAM pages | clock | diagnostic |
|---|---|---|---|---|
| 1541 | 64 | 7 | 1 MHz | 1.003 s |
| 1571 | 128 | 7 | at most 1 MHz | 1.167 s |
| 1581 | 128 | 31 | 2 MHz | 0.768 s |

The 1571 switches to 1 MHz after its diagnostic (`ptch29`), so 1 MHz bounds
it. The 1541 figure fits the "about 1.2 seconds" after RESET that OpenCBM's
`iec_reset` notes for a 1541.

#### 1581 boot file search

After its diagnostic a 1581 resets its controller and restores the head, then
looks for a `COPYRIGHT CBM 86` file (`dskint.src` sets `dejavu` bit 7, then
`cbmboot` and `utlodr.src` run `autoi` and `lookup`). It serves ATN only
afterwards, with the lines released throughout. The bound
(`bus.boot_file_search_s`, 27.38 s) is built from these terms, all from the
`DOS_1581` source and the WD177x data sheet:

| term | value | source |
|---|---|---|
| controller tick | 10 ms | CIA timer `$4E20` cycles at 2 MHz (`mrout.src` `reset_ctl`) |
| controller reset | 2 x 255 ms | `reset_ctl`: `xms` with Y = 255, twice ("no access for 500 mS") |
| step | at most 12 ms | restore/seek commands `$08`/`$18`, `+1` on a WD1772 (`reset_ctl`): rate field 00 or 01, 6 or 12 ms on both WD1770 and WD1772 |
| settle | 18 ms | `setval` (`reset_ctl`), after every seek and restore |
| restore | 79 steps | 80 cylinders (`pmaxtrk` 79); the head can be anywhere at power on |
| spin-up | `$50` ticks = 0.8 s | `motoracc` (`dskint.src`), counted down by the controller IRQ (`end_ctl`) |
| disk-change check | 2 steps + settle | `wait_mtr` steps in and out |
| seek to the directory | 39 steps + settle | track 40 is cylinder 39 (`trans_ts`) |
| revolution | 0.2 s | 300 rpm |
| ID search | 5 revolutions | WD177x: Record Not Found after 5 index pulses |
| one read try | ID search + 1 revolution + ID search | `read_ctl`: seek a header, then read the side's 10 sectors into the track cache |
| tries, `autoi` and `initdr` | 3 | `jobrtn` set: the job, then `dorec` with `revcnt` = 2 (`job.src`) |
| tries, `lookup` | 5, plus a restore and a re-seek | `jobrtn` clear: `dorec`, restore, `dorec` again (`job.src` `recov`) |

The disk jobs are two header seeks (`itrial` in `autoi` and in `initdr`), the
side-0 track read for the header and BAM (directory sectors 3-19 are then in
the track cache), and the side-1 track read when the directory chain reaches
sectors 20-39:

    mechanics  0.51 + 79 x 0.012 + 0.8 + 41 x 0.012 + 3 x 0.018  = 2.80 s
    autoi/initdr  3 x 1.0 + 3 x 1.0 + 3 x 2.2                 = 12.60 s
    lookup     5 x 2.2 + 2 x 39 x 0.012 + 2 x 0.018           = 11.97 s

A readable disk takes a small part of this: the mechanics and about a
revolution per job. The bound covers the search only; a boot file that is
found then runs, for as long as it likes. JiffyDOS replaces the ROM and its
source is not published, so whether it keeps, changes or drops the search
cannot be sourced; the bound is the stock ROM's. A JiffyDOS 1581 may also fail
`cbm_identify`, which matches the stock ROM's footprint at `$FF40` (`0x01BA`,
OpenCBM `detect.c`).

#### Measured

With a 1571 (JiffyDOS) on 8, a 1581 (JiffyDOS, disk inserted) on 9 and a
1541-II (JiffyDOS 5.0) on 10, after a reset CLK and DATA stayed low until
8.33 s, the first `wait` (device 8) returned then, 9 answered 73 (1581) and
10 answered 73 (JiffyDOS 5.0 1541), and the whole `reset`, `wait 8 9 10`,
`status 8 9 10` run took 9.8 s. The user's reading is that the 1571 held the
lines; the run did not isolate it. Each reset's `timeline` records the
evidence: the time each line was last released and each drive's first answer.

### JSON

Each step prints one record. `reset` returns `settled_s` and its `timeline`:
`transitions` (`[seconds, [lines low]]` at every change), `released` (the
last release of each line), `settled` and `answered` (each drive's first
answer, in seconds after the reset); `wait` and a first `status` give the
drive's `answered_s`. The summary lists every timeline (the run start, each
reset, each `UJ`/`U:`).

Every failed, refused-by-DOS or interrupted step carries a `bus` record, and
the summary carries one for the end of the run and for each failed drive: the
lines found low (`ATN`, `CLK`, `DATA`, `RESET`, `SRQ`) by `iec_poll`, how
long each has been low, the time since the last reset and the last ATN
sequence, and the addressed drive. `text` says it in a line, for example
`CLK low for 2.10 s since reset; DATA low for 2.10 s since reset; ATN not
asserted; reset 2.10 s ago; no ATN yet; no drive addressed`. `held_since` says
where each time starts: `seen` (the poll that first saw it low), `reset`, or
`unknown` (low when the run started, so the time is a lower bound).

### Failures and signals

Held lines name no drive, so reaching the outer limit fails the bus, not the
drive being waited for: the summary's `held` says how long the lines have
been held since the reset or since the run started, that this is past every
derived boot bound, what was seen, that a drive is holding the bus and needs a
power cycle, and that nothing was sent. No drive entry is marked failed for
it, and `hwcheck`'s recovery does not reset again.

On xumer, `adapterreset` resynchronizes the adapter and releases ATN,
CLK, DATA and SRQ before pulsing RESET. If the lines stay low after
recovery, stop and check each drive separately.

A drive that does not answer once the lines are free fails its step and the
script stops; `--keep-going` skips only that drive's later steps. A hung DOS
holds its ATN acknowledge, so it blocks every other drive's transactions too:
`--keep-going` helps with absent drives and DOS errors, and a hung drive needs
a power cycle.

SIGINT and SIGTERM stop the session after the transaction or line wait in
progress returns; the host then releases its lines (unless it is leaving a
held bus alone) and closes the adapter. Allow time for the longest transaction.

### Head safety

`command` refuses, unless `--allow-dos-bump`, the DOS commands that can step
a 1571 head to the stop ([disk.md](disk.md#dos-commands-that-move-a-1571-head-to-the-stop)):
`N` with an ID (format), `U0` burst commands other than `U0>` utilities,
`M-W` into the job queue (`$00-$0A`, which covers the 1541, 1571 and 1581
queues) and commands that run drive code (`M-E`, `B-E`, `U3`-`U8`, `&`). `I`
and directory reads are allowed; they bump only in error recovery.

It also refuses, unless `--allow-disk-write`, the commands xumer's safety
rules mark as disk writes (`N`, `S`, `R`, `C`, `V`, `B-W`, `B-A`, `B-F`, `U2`,
`UB`, `&` and `M-W` into the job queue); with the flag they go to xumer as
confirmed writes, after the drive's model is known for its write-protect
check. Formatting needs both flags:
`nybulah bus --allow-dos-bump --allow-disk-write 'command 10 "N0:NAME,ID"'`.

## Build

```sh
docker build --target runtime -t nybulah .
mkdir -p artifacts
```

## Legacy transport measurements

The S1, S2 and per-byte X procedures below document earlier firmware.
Use the xumer checklist above for new hardware runs.

## S1, both drives powered

```sh
docker run --rm --device=/dev/bus/usb -v "$PWD/artifacts:/data/artifacts" nybulah hwcheck --devs 8 10
```

## S2, one drive powered

S2 strobes ATN, so every other drive must be switched off:

```sh
docker run --rm --device=/dev/bus/usb -v "$PWD/artifacts:/data/artifacts" nybulah hwcheck --devs 10 --s2
```

## S3 (X protocol), both drives powered

S3 needs xum1541 firmware v9 or later and the plugin this image builds by
default (`OPENCBM_SOURCE=git`, pinned to OpenCBM branch `xum1541-stream`). With firmware
v10 it uses burst X ([protocol.md](protocol.md)); with v9 it falls back to
per-byte X. A local OpenCBM tree can be used instead:

```sh
docker build --build-arg OPENCBM_SOURCE=local --build-context opencbm=../OpenCBM --target runtime -t nybulah .
```

It uses only CLK/DATA, so other drives can stay on; with older firmware or the
stock plugin the step is recorded as skipped:

```sh
docker run --rm --device=/dev/bus/usb -v "$PWD/artifacts:/data/artifacts" nybulah hwcheck --devs 8 10 --proto s3
```

## S4 (1571 SRQ fast serial)

S4 needs firmware v11 or later (below) and a plugin from the same tree; the
image's default plugin is v14's.

Only a 1571 runs it (a 1541 is skipped with "s4 needs a 1571"); other drives
stay powered. `--fast` adds a second bench of s3/s4 with the 1571 at 2 MHz:

```sh
docker run --rm --device=/dev/bus/usb -v "$PWD/artifacts:/data/artifacts" nybulah hwcheck --devs 8 10 --proto s3 --proto s4 --fast
docker run --rm --device=/dev/bus/usb nybulah bench --dev 8 --protocol s4 --size 8192 --reps 100
docker run --rm --device=/dev/bus/usb nybulah bench --dev 8 --protocol s4 --size 8192 --reps 100 --fast
```

`bench` addresses `$8000` by default; on a 1571 pass `--addr 0x6000`. Look
for `errors` 0 and `rejects` (block retries) 0. To probe the USB bank
boundaries, repeat with `--size` 31, 32, 33, 63, 64, 65.

### s4 timing probes

`tools/xprobe.py` is not installed in the image; mount it. `--cia` runs
`drive/ciaprobe.s` under s3 (its SRQ pulses would confuse an s4 reply) and
prints, per timer phase, the first cycle after an SDR write at which ICR
shows the byte done (`first`) and the full hit table; s4's send period must
exceed both (protocol.md, 1571 SRQ). `--sweep` times reads of 64..8192 bytes
on the host clock and fits per-byte and per-block costs:

```sh
docker run --rm --device=/dev/bus/usb -v "$PWD/tools:/tools" --entrypoint python3 nybulah /tools/xprobe.py --dev 8 --cia
docker run --rm --device=/dev/bus/usb -v "$PWD/tools:/tools" --entrypoint python3 nybulah /tools/xprobe.py --dev 8 --protocol s4 --base 0x6000 --sweep
docker run --rm --device=/dev/bus/usb -v "$PWD/tools:/tools" --entrypoint python3 nybulah /tools/xprobe.py --dev 8 --protocol s4 --base 0x6000 --sweep --fast
```

Expected: `first` between 33 and 39 for both phases; `per_byte_us` near
42.8 (1 MHz) and 21.5 (2 MHz), `per_block_us` near 840.

`tools/sdrgap.py` runs `drive/sdrgap.s` under s4 with the adapter in its stream
receive: lone bytes through the shift register, each after a programmed idle,
metadata and plain, with or without ICR reads around the write (the 1581 stream
reads none). Per idle it prints what the adapter framed against what the drive's
ICR says the shifter sent, and saves the drive's log of the CIA around every
write. It measures the adapter's gap timeout on either drive and tells a byte the
8520 or 6526 did not shift from one the adapter missed:

```sh
docker run --rm --device=/dev/bus/usb -v "$PWD/tools:/tools" -v "$PWD/artifacts:/data/artifacts" --entrypoint python3 nybulah /tools/sdrgap.py --dev 9 --gaps 0 1 3 6.5 15 --save /data/artifacts/sdrgap-1581.json
docker run --rm --device=/dev/bus/usb -v "$PWD/tools:/tools" --entrypoint python3 nybulah /tools/sdrgap.py --dev 8 --gaps 3 6.5 15
```

Expected with firmware v14: every run `adapter done, drive done, 12/12 seen`
(and `10/10 shifted` in the ICR mode). Firmware v12 and v13 time out on any idle
of 3.5 ms or more (their 20 ms count overflowed the AVR's 16-bit int to 3.6 ms;
`docs/vice.md`), which is why every 1581 stream ended after START: the stream's
keepalive comes 6.4 ms after the last byte.

`tools/ipprobe.py` runs `drive/ipprobe.s` on a 1581 (or, with `--sim`, the
simulated one): after each WD command sequence (`force` `$D0`; `seek` `$D0`, a
zero-step Seek; `seek_force` those then `$D0`; `read_track` `$D0`, Read Track)
it logs every change of busy, IP, T0 and MO with timer B stamps for
`--revolutions`, and reports the IP rises, their spacing and when MO and busy
changed:

```sh
docker run --rm --device=/dev/bus/usb -v "$PWD/tools:/tools" -v "$PWD/artifacts:/data/artifacts" --entrypoint python3 nybulah /tools/ipprobe.py --dev 9 --save /data/artifacts/ipprobe-1581.json
```

Measured on the 1581 (firmware v14, 12 revolutions): `seek` 12 IP rises 200247
to 200261 us apart, IP high 3.14 to 3.17 ms, live after MO fell; `force` and
`seek_force` no IP edge at all (status `$80`, then `$00` when MO fell).

`tools/rtslips.py` homes a 1581, reads the cylinder's sectors through
`readsec` as the reference, streams Read Sector, then `--captures` streamed
single-revolution Read Tracks; it classifies each bad data field as a
re-frame at a false sync (`mfm.false_syncs`: an A1 or C2 sync pattern off the
cell phase inside the data, where Read Track, its mark detector on
throughout, re-frames and then delivers clock bits as data) or bytes lost,
with the timer B wraps inside the loss's span. `--pads` runs Read Track
through `drive/rtpoll.s`, which polls the status every 18 + 5 P cycles (a
byte waits at most 31 + 5 P), for the WD's DRQ window:

```sh
docker run --rm --device=/dev/bus/usb -v "$PWD/tools:/tools" -v "$PWD/artifacts:/data/artifacts" --entrypoint python3 nybulah /tools/rtslips.py --dev 9 --max-steps N --captures 40 --save /data/artifacts/rtslips.json
docker run --rm --device=/dev/bus/usb -v "$PWD/tools:/tools" -v "$PWD/artifacts:/data/artifacts" --entrypoint python3 nybulah /tools/rtslips.py --dev 9 --max-steps N --captures 0 --pads 1 2 3 4 5 6 --reps 4 --save /data/artifacts/rtpoll.json
```

Measured on the 1581 (cylinder 39, firmware v14): every Read Track ends with
Lost Data, `rtpoll` at a 23-cycle pass included, with no byte missing, so
Read Track's `$84` does not mark a lost byte: the byte count against the
stamps and the decode do. Waits up to 41 cycles lose nothing; 46 and 51 lose
the misframed byte before an A1 sync (harmless to the decode); 56 and over lose
bytes throughout. Every byte the stream lost inside a data field had a timer B
wrap in its span (the `dl` wrap pass then made a byte wait 58 cycles). Random
sector data carries a false sync in practically every field, so Read Track
recovers only sparse sectors; data comes from Read Sector, and Read Track gives
the layout, gaps and IDs.

Every read path now takes a byte within 41 cycles of its DRQ (`docs/protocol.md`,
stream engine bounds). `tools/drqwait.py` reports each path's longest wait on
vagrant-moses's WD across spindle speeds (the stream paths 40, `readsec` 38; the paths
before the fix 57 and 46). After the fix, 40 captures per side lost no byte,
both sides ending `$84` throughout: side 0's only bad field is sector 1's data
re-framing at its false sync (40/40), side 1's sector 1's ID (24/40)
(`artifacts/issue56/rtslips-fix-1581-39-s{0,1}.json`).

`mfm.read_track_view` against those captures (fixture `tests/data/rt1581`):
both fields re-frame in every revolution, and the following bytes equal the
model. The byte at the sync is the old phase's data bits (`$14` for both
false C2 syncs, the clock bits of `$5224`). Side 0 sector 1's data: 20/40
exact, 19/40 lost the byte 9 cells (36 cycles) before the sync byte, 1/40
had no sync byte. Side 1 sector 1's ID: 10/40 exact, 24/40 lost the byte 7
cells (28 cycles) before, 6/40 had no sync byte. Before every A1*-run the
C2 pattern across $00 A1* re-frames: in phase it reads `$14` (85%) or
nothing; a restart 4 or 5 cells after a byte or sync never delivered one.
The model delivers the sync byte from 7 cells on, always.

```sh
python tools/drqwait.py --rpm 297 300 303
```

`tools/whole_disk.py` writes a random D81 to a blank simulated 1581 over s4
(Write Track and Write Sector by SRQ, verified through the stream), reads it
back through the stream and compares the images byte for byte. It prints the
wall time of each phase, the simulated time and the host load as JSON;
`--limit S` fails a run slower than S seconds.

```sh
python tools/whole_disk.py --limit 155
```

## Disk survey (read-only)

With a formatted disk in each drive, `--disk` adds one read-only step per
drive. It captures one track per density zone and reports bytes, sync lengths,
byte period, overrun risk and decoded sectors, plus the RPM measured from the
index on a 1571 (see [disk.md](disk.md)). It never writes:

```sh
docker run --rm --device=/dev/bus/usb -v "$PWD/artifacts:/data/artifacts" nybulah hwcheck --devs 8 10 --disk
```

Every capture of the step is saved next to the log, in
`hwcheck-<time>/dev<N>/` (`locate`, `survey` and, on a 1571, `index` records),
for `Capture.load` and `ramcheck --reference`.

## RAM capture check

`nybulah ramcheck` homes a 1571 through `Nibbler.home` (within `--max-steps`
outward steps, never bumping) or locates a 1541 from its headers, then per
`--halftracks` entry streams one revolution (s4, firmware v12) and takes
`--repeats` RAM captures (BITS, TB and TS passes, started as `--start`, after
`--settle-ms`). Each RAM capture is compared with the stream and any
`--reference` records of the same halftrack, sector by sector from the header:
`differ` counts bytes the drive latched differently, `extra_syncs` the syncs
(byte offset, bits) the merge found where the reference has none over the same
bytes. Every capture is saved under `--save`.

```sh
docker run --rm --device=/dev/bus/usb -v "$PWD/artifacts:/data/artifacts" nybulah ramcheck --dev 8 --max-steps N --halftracks 36 50 --save /data/artifacts/ramcheck
```

## Drive RAM test

`nybulah ramtest` tests the drive RAM the captures use, separating RAM faults from
link faults. Tested pages: zero page, the stack, the monitor (`$0500` up) and I/O
(`ramprobe.io_mask`) excluded.

| model | regions |
| --- | --- |
| 1541 | base `$0200-$04FF`, expansion `$8000-$9FFF` |
| 1571 | base `$0200-$04FF`, expansion `$6000-$7FFF` |
| 1581 | `$0200-$04FF`, `$0800-$1FFF` |

1. Address check: every page filled with its page number, then with its offsets,
   all written before any is read back. Pages that differ, and pages whose number
   was read elsewhere, are unsafe to hold the test code.
2. Transfer: seeded (`--seed`) random blocks and their inverse written over the
   link and read back.
3. March: `drive/ramtest.s` runs March C- (A. J. van de Goor, *Testing
   Semiconductor Memories: Theory and Practice*, Wiley 1991:
   ⇕(w0) ⇑(r0,w1) ⇑(r1,w0) ⇓(r0,w1) ⇓(r1,w0) ⇕(r0), detecting stuck-at,
   transition, address decoder and coupling faults) at full CPU speed, one
   element per monitor `J`, for each data background (`--backgrounds`): solid
   (`$00`, `$FF` as its inverse), checkerboard (`$55`/`$AA` by address), the
   word-oriented `$33` and `$0F` (van de Goor and Tlili, DATE 1998, intra-word
   coupling) and the address's low and high bytes (decoder faults, aliasing). The
   code is relocated to two disjoint sound placements (lowest first) and run from
   each over every tested page outside it, so every page is tested at least once.
   Each element counts mismatches per page and logs the first 16 (address,
   expected, read).

Tested RAM is backed up first and restored afterwards; `--repeats` repeats the
transfer and march. The JSON report has per region the tested `bytes`,
`untested` pages, `passes` (backgrounds x repeats), march `failures` with
`failing_pages`, the `logged` failures and per failing address the OR/AND of the
failing XORs with `stuck0`/`stuck1` (bits only ever read low/high); a coupling
fault shows at its victim's address. The
address check and transfer report their mismatches the same way; `ok` is false on
any failure, mismatch or untested page.

```sh
docker run --rm --device=/dev/bus/usb nybulah ramtest --dev 8 --transport s4
docker run --rm --device=/dev/bus/usb nybulah ramtest --dev 9 --transport s4
docker run --rm --device=/dev/bus/usb nybulah ramtest --dev 10 --transport s3
```

The image's entrypoint is the `nybulah` command; `bench` and `ramprobe` are
its other subcommands (`nybulah <command> --help`), e.g.
`nybulah bench --dev 10 --protocol s3`.

## Test pattern

`nybulah pattern` writes a known track and checks every capture path against
it (`nybulah/analysis/pattern.py`). The pattern is one revolution, regenerated
from `--halftrack`, `--density` (default: the track's zone; any density on any
halftrack), `--seed` and `--region`:

| group | contents | expected |
|---|---|---|
| `gcr_all` | GCR of every byte $00-$FF | exact |
| `sync<n>` | four syncs: n = 10, the hardware minimum; 40, DOS's; one just past the TB pass's T2 low byte span and one past the TS release-wait counter span, each tagged and followed by $55 | exact, runs measured |
| `weak` | 32 $00 bytes (no flux) | unstable |
| `resync` | a 40-one sync and tag | exact |
| `random` | seeded GCR filling the revolution | exact |
| `gap55` | 64+ $55 bytes ending on a byte boundary | exact, framing |
| `dos` | 4 DOS sectors (header track `H/2`, ID `NY`) | exact |

`--region weak` replaces `weak` by runs of k, 4k, 16k and 64k bytes, k the
bytes spanning the TB pass's T2 low byte at the density (8, 32, 128, 512 at
density 0): per length a `noflux<n>` run of $00 and a `badgcr<n>` run of $44
(zero runs of three, which GCR never writes), each after its own tagged
40-one sync (`tag<i>`) so it can be found. A run ends with the zero before
the next sync, since the byte a sync interrupts is never latched.

It is sized for the shortest revolution within the unmeasured speed tolerance.
The write first measures the drive's cells per revolution at the pattern's
density (a probe sync, `cells` below), then writes `--lead` $55 bytes (default:
all the filler, so the pattern comes last), the pattern, and $55 to whole pages
covering a fast revolution. The lead varies the time from the write's start to
the pattern's; a lead too short lets the write's end reach the pattern again
and is refused with the range that fits. `truth.json` (under `--save`) holds
each region's bit offset, length and expected bits, the density, the measured
`cells`, the `lead` and the variant.

`verify` aligns each capture to the pattern: FFT cross-correlation places each
revolution's copy, a banded edit distance then counts per group bit errors,
its band widened to reach every stable stretch between unstable regions (each
placed by its own exact bits, since an unstable region reads at any length, so
a misread there shows as its insertions or deletions only),
insertions and deletions (sync length differences reported apart, per sync as
written against found), the drift and the $55 byte framing, the revolution
length read against `--cells` (the distance between copies of the stable bits,
less what each unstable region read beyond its written length; null where no
stable bit is read in both copies), and per unstable group (`weak`, or each
`noflux`/`badgcr` run) its instability across repeats (`summary.<path>.unstable`,
all paths in `summary.unstable_all`). Verify takes no `--lead` and refuses
one: alignment finds the pattern wherever the write's lead put it, and the
index angles come from the index-started capture below, so the lead only
changes where the pattern sits, not how it is found (`truth.lead` in a verify
report is null). Each capture is also digested against the
latched truth and, for RAM captures, the streams (`ramcheck`). RAM captures with
a TB pass get a speed trace (byte period over `--window` bytes against byte
index) with each excursion's start byte, peak percent, oscillation period and
decay in ms.

On a 1571, verify takes one more RAM capture whose BITS pass starts at an index
edge (`ram-index-H.npz`); its start, placed from the nearest bits of a stable
region, places the index on the pattern.
Every capture start (`start_angle.index`) and speed excursion (`angle.index`)
then gets its angle after the index, and `index.pattern_angle` is the pattern
start's. Stream INDEX metadata is reported per stream (`index`: edges, their
track positions from stable bits, how the stream ended, `wd_status`: the WD1770
status the stream began from, `index_level`: the index level at its end) and
against that reference (`index.stream_edge_offsets`) but not used for it; an
edge inside an unstable region has no position and is listed by region
(`index.stream_edges_unstable`); `index.ram_index`
lists each index-started RAM capture's status and the WD1770 status prep left.
A stream whose drive saw no index edge ends `noindex` (END_NOINDEX after its
two-revolution timeout) with no INDEX; `index.drive_end` lists the ends. A
`noindex` stream whose `wd_status` has bit 0 set (busy) never had the WD1770
in type I status; with it clear, the index signal itself did not toggle.

BITS, TB and TS each read their own revolution, so an unstable region (no
flux, or GCR with zero runs longer than two) can read as bytes in one pass and
as ones run into the next sync in another, and the passes then latch different
byte counts after it. The merge finds the unstable bits of the BITS pass with a
two-source hidden Markov model (`nybulah/unstable.py`): written GCR emits each
bit given the two before it and never a third zero; unstable bits come from
structureless noise. Both sources and the switch rates are fitted to the
capture by expectation maximisation, and a noise run counts only where it holds
a zero run GCR cannot write.

TB and TS events (TB's syncs, TS's SYNC lows) are then placed on the BITS
bytes by dynamic programming over their offsets (`nybulah/eventalign.py`).
Every pass reads the same track, so the offset holds between events unless the
bytes between them read differently. An offset rise at an event (BITS latched
bytes the pass hid in its sync) is explained when the BITS noise run ending
at the landing holds that many bytes, counting the byte the sync interrupted;
a fall (the pass latched bytes BITS hid) is explained when such a run ends at
the landing, as the passes latch noise at different rates. Any other change is
unexplained: a rise bounded by the bytes the event's own measured wait could
hold (TS miscounts, timer wraps TB cannot see), a fall by the bytes since the
previous event, and the first event (an anchor matched at another angle where
its bytes recur) by any amount. A path is ranked by events landing on no
capable boundary outside noise, then unexplained changes, then events landing
inside noise, then changes, then the evidence of its landings: the rarity of
the latched ones before a sync and, above it, landing on a sync the other pass
placed that fits the event's timing. A large jump across stable data is
therefore impossible, not merely costly. TB and TS land, where they can, on
each other's syncs that fit their timing, TS's timer wraps go to the TB byte on
its BITS boundary, and where TB slipped unseen TS measures the syncs. Anchors
are chosen clear of unstable bytes.

Over a known revolution a pass position inside the BITS bytes is that byte;
only positions past their ends stand for the byte a whole turn away, since the
turns need not latch the same count across an unstable region. A TB or TS
sync, anchored or not, lands at its nearest turn inside the BITS bytes, and
also whole turns from there for as long as those bytes recur. The speed trace
takes only TB intervals the merge placed on single latched bytes outside noise.
A sync restored next to an unstable region is timed by the pass that saw it,
whose revolution may have read the region as ones, so in the `weak` variant a
restored run can extend past its written sync into the tag after it.

`cells` writes a probe sync on `--halftrack` (destroying that halftrack only,
once per density) and measures the cells per revolution at each of
`--densities`, with the implied rpm; on a 1571 it also takes a RAM capture
started at the index, whose two index edges give the index period (µs) and the
cells it implies at that density. Captures run at 1 MHz (the track code is
cycle-timed for it), so there is no clock option.

`halftracks` only reads: per halftrack, `--repeats` streams (1571 with s4) and
RAM captures, each aligned to `--truth` with its copies found, covered exact
bits, bit errors, slips and `match` (the fraction of covered exact bits read as
written), which measures cross-talk from the pattern's halftrack. Halftracks
outside 2..`max_halftrack` (84, `nibbler.MAX_HALFTRACK`, reached without
touching either stop) are skipped and listed.

Commands, with H the pattern's halftrack, N the homing bound, C the written
`cells` and T a `truth.json`; drive 8 is the 1571 (s4), drive 10 the 1541:

1. Measure cells per revolution on a scratch halftrack (destroys halftrack S
   only):

   ```sh
   docker run --rm --device=/dev/bus/usb -v "$PWD/artifacts:/data/artifacts" nybulah pattern cells --dev 8 --transport s4 --halftrack S --densities 0 1 2 3 --max-steps N --save /data/artifacts/pattern/cells8
   docker run --rm --device=/dev/bus/usb -v "$PWD/artifacts:/data/artifacts" nybulah pattern cells --dev 10 --transport s3 --halftrack S --densities 0 1 2 3 --save /data/artifacts/pattern/cells10
   ```

2. Write on #8 (homes within `--max-steps` outward steps, never bumps; seeks to
   H; writes a probe then the pattern on halftrack H side 0 only). Note `cells`
   and `lead`. Add `--density D` for a non-zone density, `--lead L` to move the
   pattern within the write, `--region weak` for the weak variant.

   ```sh
   docker run --rm --device=/dev/bus/usb -v "$PWD/artifacts:/data/artifacts" nybulah pattern write --dev 8 --transport s4 --halftrack H --max-steps N --save /data/artifacts/pattern/write
   ```

3. Verify on #8 (same homing; reads H only: `--repeats` streams and RAM
   captures, and one RAM capture from the index), with the same `--density`
   and `--region` as the write:

   ```sh
   docker run --rm --device=/dev/bus/usb -v "$PWD/artifacts:/data/artifacts" nybulah pattern verify --dev 8 --transport s4 --halftrack H --max-steps N --repeats 3 --cells C --save /data/artifacts/pattern/dev8
   ```

4. Read neighbouring halftracks against the truth (reads only):

   ```sh
   docker run --rm --device=/dev/bus/usb -v "$PWD/artifacts:/data/artifacts" nybulah pattern halftracks --dev 8 --transport s4 --truth /data/artifacts/pattern/write/truth.json --halftracks H-1 H+1 --max-steps N --save /data/artifacts/pattern/near8
   ```

5. The user moves the disk to #10.

6. Verify on #10 (locates from DOS's track and the headers under the head,
   never bumps, refuses if neither places it; reads H only by RAM captures).

   ```sh
   docker run --rm --device=/dev/bus/usb -v "$PWD/artifacts:/data/artifacts" nybulah pattern verify --dev 10 --transport s3 --halftrack H --repeats 3 --cells C --save /data/artifacts/pattern/dev10
   ```

When neither DOS's track nor the headers under the head place it (a blank or
unformatted halftrack after a reset), `--search-steps S` on `write`, `verify`,
`cells` and `halftracks` steps the head outwards one halftrack at a time, at
most S steps, until headers place it or, on a 1571, the track 00 sensor turns
on and homing takes over; S steps with neither is refused. S is the caller's
promise that the head is at least S + 2 halftracks from the stop (it never
reaches the stop). On a 1571 the search's steps count towards `--max-steps`.

Saved captures are compared again offline with
`nybulah pattern compare --truth artifacts/pattern/dev8/truth.json artifacts/pattern/dev8/*.npz`.

## 1571 head homing probe

`nybulah homeprobe` reads the 1571's track 00 sensor (VIA1 PA0, 16 raw reads
and DOS's debounced test), the stepper phase and DOS's track, and prints the
homing plan as JSON. Without `--step` it never steps. What to run, in order,
with drive 8 the 1571 and a formatted disk inserted:

1. Dry run; the head does not step (`--headers` spins the disk to read them):

   ```sh
   docker run --rm --device=/dev/bus/usb nybulah homeprobe --dev 8 --headers
   ```

   Expect `sensed` false and `pa0` all 1 unless the head is within
   halftracks 2-5;
   `phase` = (2 × `dos_track` + 2) & 3 when DOS left the head on its track;
   `estimate` = 2 × the header (or DOS) track; `outward_steps` =
   `estimate` - 2, `inward_steps` 0 (7 when sensed).

2. Step, capped at the plan from step 1 (it refuses a larger one):

   ```sh
   docker run --rm --device=/dev/bus/usb nybulah homeprobe --dev 8 --headers --step --max-steps N
   ```

   with N the dry run's `outward_steps` (34 from track 18). Expect `trace`
   to end `[2, true, 0]`, every phase = (halftrack + 2) & 3, the sensor clear
   above `sensor_edge` and on from it down, and `sensor_edge` 2-5. The head
   returns to the estimate, and `$22` names it. A `TrackError` means a
   reading contradicted the position and the head stayed where it was read;
   every outward step started from halftrack 3 or more by the estimate.

## 1571 streaming (firmware v12)

Measured on drive 8 (1571, 2 MHz), firmware v12:

| probe | result |
|---|---|
| `xprobe.py --cia` | CIA flag 34 cycles after SDR on both timer phases |
| `xprobe.py --sweep --fast` | 21.40 µs per byte, 1.08 ms per block |
| `streamprobe --halftrack 36` | adapter and drive `done`; 2 index edges, 6982 bytes per revolution; 76 syncs; 19/19 sectors |
| `streamprobe --halftrack 2 --revolutions 3` | adapter and drive `done`; 4 index edges, 7522 bytes per revolution each; 164 syncs; 21/21 sectors |
| `read --transport s4` (D64) | 683 sectors, 0 errors, one capture per track, 25.5 s; identical to the 1541-II's RAM-path read of the same disk |


A stream reports every sync of 28 ones or more at any zone and DOS syncs
always; shorter ones only when a SYNC read falls inside the pulse
(protocol.md, Sync detection). For short syncs run `syncprobe` with
`--sense N`, which streams the track and then times every SYNC pulse with
the sensor pass: on drive 8 the pattern disk's 10-ones sync at halftrack 30
is a one-cell pulse the stream never reports and the sensor records.

After xumer verification, use a formatted disk in the 1571 at device 8.

1. Memory only, no head movement: the s4 benches and timing probes above
   (`bench --protocol s4 --addr 0x6000`, with and without `--fast`;
   `xprobe.py --sweep --protocol s4 --base 0x6000`).
2. Homing dry run (`homeprobe --dev 8 --transport s4 --headers`, no steps).
3. One track, one revolution, homed through `Nibbler.home` within the dry
   run's `outward_steps` (N); the probe refuses a larger plan and never
   bumps:

   ```sh
   docker run --rm --device=/dev/bus/usb -v "$PWD/artifacts:/data/artifacts" nybulah streamprobe --dev 8 --headers --max-steps N --halftrack 36 --save /data/artifacts/stream-36.npz
   ```

   Expect `adapter` and `drive` "done", 2 `index` positions about 6980
   bytes apart (`revolution_bytes`, zone 2; sync bits are not bytes) and `syncs` near 38 (19 sectors).
4. Zone 3 (the tightest byte period) and several revolutions:

   ```sh
   docker run --rm --device=/dev/bus/usb -v "$PWD/artifacts:/data/artifacts" nybulah streamprobe --dev 8 --max-steps N --halftrack 2 --revolutions 3 --save /data/artifacts/stream-2.npz
   ```

   (N again from the plan; 34 with the head left on track 18). Expect about
   7690 bytes per revolution and 4 `index` positions.
   `adapter` "overrun" means the host did not drain the stream in time;
   "framing" or "timeout" a drive or line fault (the drive stops on ATN).
5. A whole disk without expansion RAM; every track streams on a 1571 with
   v12 (`.d71` reads both sides):

   ```sh
   docker run --rm --device=/dev/bus/usb -v "$PWD/artifacts:/data/artifacts" nybulah read --dev 8 --transport s4 /data/artifacts/disk.d64
   ```

## 1581

### Hardware (sources)

| fact | value | source |
|---|---|---|
| CPU | 6502A at 2 MHz (16 MHz oscillator Y1 / 8 by 74LS93 U10; WD clock 8 MHz) | service manual PN-314982-01 parts list, schematic 252380 sheet 2 |
| memory map | RAM `$0000-$1FFF`, `$2000-$3FFF` unused, 8520A CIA `$4000-$5FFF` (16 registers mirrored), WD1770/1772 `$6000-$7FFF` (4 registers mirrored), ROM `$8000-$FFFF` | sheet 1 (74LS139 U6), service manual memory map |
| DOS RAM | buffers `$0300-$09FF`, BAM `$0A00-$0BFF`, track cache `$0C00-$1FFF` | service manual RAM usage, DOS `equate.src` |
| CIA port A | PA0 side select (0: head 1), PA1 /RDY, PA2 /MOTOR (0: on), PA3-4 device switches, PA5 power LED, PA6 activity LED (1: lit), PA7 /DISK CHANGE | DOS `iodef.src`, sheets 2-3 |
| CIA port B | PB0 DATA in, PB1 DATA out, PB2 CLK in, PB3 CLK out, PB4 ATN acknowledge, PB5 fast serial direction, PB6 /WPRT, PB7 ATN in | `iodef.src`, sheet 3 |
| ATN | FLAG = ATN (ICR bit 4 on its falling edge); DATA pulled iff PB4 = 1 and ATN asserted (74LS00 U7) | sheet 3, `irq.src`, `sieee.src` |
| fast serial | CNT on SRQ, SP on DATA through 74LS241 U13 and 7407 U11, direction PB5; timer A is the shift clock | sheet 3, service manual "programmable baud rate" |
| WD177x | DDEN tied low (MFM only); DRQ not connected; index (drive pin 8) and TR00 (pin 26) only to the WD; /WPRT also on PB6 | sheet 2 |
| WD step rates | 1772: 6/12/2/3 ms, 1770: 6/12/20/30 ms; DOS uses `$08` on 1770 boards and `$09` on 1772 boards (J1 sensed through the 8520 TOD counter); nybulah uses 12 ms (r1r0 = 01) | WD1772 datasheet, `mrout.src` reset_ctl, sheet 3 note |
| format | 80 cylinders x 2 sides x 10 sectors of 512 bytes, 250 kbit/s at 300 rpm (6250 bytes, 32 us a byte); ID side byte H = 0 on head 1 | service manual specifications, `mrout.src` fmtrk |
| logical | track 1-80 = cylinder 0-79; sectors 0-19 on H = 0, 20-39 on H = 1, two per physical sector | `msub.src` trans_ts |
| head motion by the DOS | Restore at power-on and reset, in job error recovery, format and burst query | `dskint.src`, `job.src`, `burstc.src`, `patch.src` |
| fast host flag | an idle 1581 sets it after 8 SRQ rises (shift register in input mode, `irq.src`, lock bit set at init) and clears it only on UNLISTEN, UNTALK or a framing error (`sieee.src`); while set a TALK answers over the shift register | DOS source |

### WD177x programmed I/O timing

The WD's 8 MHz CLK and the CPU's 2 MHz come from the same 16 MHz Y1 (sheet 2), and
DDEN is grounded, so the data sheet's MFM column applies in exact CPU cycles:

| from | to | delay | cycles | source |
|---|---|---|---|---|
| command register write | busy (status bit 0) valid | 24 us | 48 | WD1772 datasheet, status register "Delay Req'd", MFM |
| command register write | status bits 1-7 valid | 32 us | 64 | same table |
| register write | read of the same register | 16 us | 32 | same table; "Floppy Disk Controller Devices" |
| Force Interrupt | next command | 16 us | 32 | type IV commands |
| type I command | first step pulse | 24 us or more (DIRC valid before it) | 48 | type I commands |
| Write Track | first Data Register load | within 3 byte times (32 us each) | 192 | Write Track |
| Write Track / Write Sector DRQ | next Data Register load | before the WD takes it, one byte time (32 us at 250 kbit/s) after DRQ | 64 | Write Track, Write Sector |

The datasheet allows a write up to the next byte boundary; the DOS (`fmtrk`)
writes within about 21 cycles of a DRQ, an unrolled loop per field. nybulah's
Write Track feed (`writetrk`) decodes its run-length image between writes and
keeps every write-to-write path, a token decode included, under a byte time, so
a DRQ is written within one poll pass and the write (40 cycles) whatever the
image, 24 or more cycles before the WD takes the byte; Write Sector's feed is
built the same way; a decode between a DRQ
and its write would eat into that margin, and on hardware a thin margin sets
Lost Data (`$84`). vagrant-moses's WD measures that margin (`drq_slack`) and can make
the WD take each byte early (`drq_lead`); the tests run Write Track and Write
Sector with the WD taking bytes 24 cycles early.

The DOS issues every command through `wdbusy` (`msub.src`): write, poll until busy
reads set, then `delay16`; `wdunbusy` polls until it reads clear; `wdabort` waits
three `delay40` after `$D0`. nybulah issues every command and force interrupt
through `WDISSUE` (`drive/mfm.inc`): the first status read comes 5 n + 5 = 65
cycles after the write (n = 12 loop passes), past both validity delays, so a
busy bit that reads clear there means the command has ended; no command follows
a force interrupt sooner. The simulator (vagrant-moses's WD, `Drive.wd`) returns the register as it was
before a command write until each delay has passed and counts such reads in
`early`; every 1581 drive-code test asserts none.

Type I status (MO) is shown after a type I command or a force interrupt while
idle, but IP and T0 are updated only by a type I command (datasheet status note
4 for T0; `tools/ipprobe.py` for IP: after an idle `$D0` the 1581's IP never
rises, after a zero-step Seek it follows every index, MO on or off):
on the 1581 an idle `$D0` reads `$80` with the head on cylinder 0
(`artifacts/hw11/dry2.json`). TR00 reaches only the WD (sheet 2: drive pin 26 to
WD pin 23, not the CIA), and the DOS never reads T0 (only Restore uses TR00). So
`sense` and every homing check force an interrupt, then issue a Seek to the
track register's own value (data register = track register: no step pulse,
Seek flowchart) and read T0 once it ends. A `$D0` written while idle can read busy, with T0 and IP clear, past the
datasheet's delays (status `$81` with the head on TR00, `artifacts/hw11`); the
datasheet gives no duration and the DOS waits for busy to clear after `$D0`
(`wdabort`). nybulah does the same (`WDIDLE`, bounded by a timer B wrap) after
every force interrupt, so T0 is read only once busy reads clear. A command
written in that window is not accepted. The h flag (bit 3, set in every command as by the DOS) skips the six-index
spin-up wait; MO still rises with each command and falls after nine idle index
pulses, so with the spindle stopped status bit 7 stays set (hardware runs show
`$80` idle). MO is not wired on the 1581: CIA PA2 runs the motor, and Restore and
Seek step without it.

A bounded Restore reports what the WD did (`restore` in `homeprobe` JSON, also
when homing fails): `first_status` (busy should be set: `busy_seen`), `end`
(`busy_fell`: the WD found TR00 itself, before the last allowed pulse;
`deadline`: the (c - 1/2) x 12 ms force interrupt stopped it, the normal end
when c equals the distance, since the WD checks TR00 a step time after each
pulse), `last_status`, `forced_status` (after the zero-step Seek; T0 decides), `track_register` (`$FF`
less the pulses when stopped by the deadline, 0 when the WD found TR00),
`elapsed_us`, `pulses`, `settled_status` and `settled_t0` (TR00 sensed again
after the 18 ms settling time; homing fails without it and the head is not moved
again).

nybulah uses no ROM routine and no DOS variable, so a JiffyDOS 1581 ROM behaves as the
stock one. Its only DOS interface is the job queue at `$0002` (job 0), documented in
the 1581 user's guide, to run job `$82` (controller reset: track cache invalidated,
no head movement) after a session that used the track cache RAM.

### What can be captured and written

| | capture | write back |
|---|---|---|
| IDs (C, H, R, N incl. wrong track, side or size codes, duplicates, extra sectors, cylinder 80) | Read Address stream, with times | Write Track |
| sector data, data CRC errors, deleted data marks, odd sizes 128-1024 | Read Sector | Write Track / Write Sector |
| ID CRC errors | Read Address status | Write Track (two plain bytes for the CRC) |
| gaps, marks, layout | Read Track (gap bytes may read wrong at write splices and false C2 resyncs in data fields; data from Read Sector) | Write Track, except bytes `$F5-$F7` |
| revolution time, sector timing | stamps per command (first byte, end), index edges | no (fixed 8 MHz clock and motor speed) |
| fuzzy bits | differences between reads | no |
| no-flux areas, clock bits | no (reads as data `$00`) | no |
| long/short tracks, IDs over the index | from stamps and Read Track | no |

### What to run (1581 on device 9)

Use the pinned xumer build. Reserve expendable media for the write test.

1. Run `nybulah hwcheck --devs 9 --proto s4`. Check for zero benchmark
   errors and a successful DOS cache check.
2. Dry run, no stepping (the motor turns, one ID is read):

   ```sh
   docker run --rm --device=/dev/bus/usb nybulah homeprobe --dev 9 --transport s4 --headers
   ```

   Expect `t0` false unless the head is on cylinder 0, `index` toggling between
   runs, `period_us` near 200000, `id` with `c` equal to `estimate` (source
   `id`), `track_register` equal to it if DOS last moved the head, and `steps` =
   `estimate`.
3. Homing, bounded by the dry run's `steps` (N): Restore never sends more than N
   step pulses and fails if TR00 is not sensed; the head returns to the estimate.

   ```sh
   docker run --rm --device=/dev/bus/usb nybulah homeprobe --dev 9 --transport s4 --headers --step --max-steps N
   ```

   Expect `homed` true and `restore` with `busy_seen` true, `end` `deadline`,
   `pulses` equal to the estimate, T0 (`$04`) in `forced_status` and
   `settled_t0` true.
4. One track, streamed (homes as in 3 first):

   ```sh
   docker run --rm --device=/dev/bus/usb -v "$PWD/artifacts:/data/artifacts" nybulah streamprobe --dev 9 --max-steps N --cylinder 39 --revolutions 2 --save /data/artifacts/stream-1581-39.npz
   docker run --rm -v "$PWD/artifacts:/data/artifacts" nybulah info /data/artifacts/stream-1581-39.npz
   ```

   Expect `adapter` and `drive` "done", `revolution_bytes` near 6250,
   `revolution_us` near 200000, 10 IDs a revolution with `c` 39, no ID CRC errors.
   Measured with firmware v14 (`artifacts/stream-1581-39-v14.npz`): the track
   stream `done`/`done`, 6254 and 6257 bytes, 200226 and 200232 us, Read Track
   status `$84` (Lost Data) on both revolutions and two sector errors in the
   decode (Read Track's re-framing and the stream's former wrap pass:
   `tools/rtslips.py`, issue #56). Sector 1 still fails under Read Track: its
   data holds a false sync; Read Sector reads it.
   The ids stream's index wait (`op 0`) seeks to the track register's own value
   after its `$D0`, since an idle `$D0` freezes IP on this WD (`tools/ipprobe.py`,
   issue #57); it ends `done`/`done` with 24 IDs, no ID CRC errors and three index
   stamps (`artifacts/issue57/stream-1581-39.npz`).
5. A whole disk, read (and, on a scratch disk, written and verified):

   ```sh
   docker run --rm --device=/dev/bus/usb -v "$PWD/artifacts:/data/artifacts" nybulah read --dev 9 --transport s4 --max-steps N /data/artifacts/disk.d81
   docker run --rm --device=/dev/bus/usb -v "$PWD/artifacts:/data/artifacts" nybulah write --dev 9 --transport s4 --max-steps N /data/artifacts/disk.d81
   ```

   Expect `errors` 0 on a good disk, `failed` empty after the write. Each session
   ends with DOS job `$82`; after a write, use DOS on the disk only after that.

## Expected results

| device | model   | expansion RAM  |
|--------|---------|----------------|
| 8      | 1571    | `$6000-$7FFF`  |
| 10     | 1541-II | `$8000-$9FFF`  |

Transfer rates measured on a ZoomFloppy, both drives powered, 8 KB blocks
(bytes/s). Burst X and s4: 100 blocks each way per column, no data errors and
no checksum retries; s4 also at 1–4096 bytes across the USB bank boundaries:

| path | firmware | 1541-II | 1571 1 MHz | 1571 2 MHz |
|------|----------|---------|------------|------------|
| M-R | any | 463 | 461 | |
| S1 read / write | any | 1634 / 1493 | 1669 / 1498 | |
| X read / write | v9 | 9102 / 8278 | 9105 / 8277 | 18176 / 16523 |
| burst X read / write | v10 | 14263 / 18158 | 14271 / 18153 | 28300 / 35877 |
| s4 read / write | v12 | | 23420 / 22261 | 46372 / 37052 |
| s4 read / write, simulated | v12 | | 23600 / 22400 | 47200 / 37700 |

`nybulah bench --protocol s3 --fast` (or s4) runs a 1571 at 2 MHz for the
transfer (VIA1 PA5) and returns it to 1 MHz before handing back to DOS; an s4
drive restores PA5 itself on any exit. Burst X and s4
predictions and margins are in [protocol.md](protocol.md).

## Probe safety

Blocks that decode to I/O are never written:

- 1541: any address with A15=0 and A12 or A11 set (VIA1 `$1800`, VIA2
  `$1C00`, open bus and their mirrors).
- 1571: `$0800-$5FFF` (VIAs, WD1770 `$2000-$3FFF`, CIA `$4000-$5FFF`, and the
  undocumented decode below `$1800`).

- 1581: nothing is probed; its free run is the DOS track cache `$0C00-$1FFF`,
  after which hwcheck runs DOS job `$82` (`dos_cache` step).

Each probe writes a two-byte marker that never equals open-bus reads, then
restores every byte it changed, including base RAM reached through mirrors.

## Drive watchdog

The monitor runs VIA1 timer 1 free-running with its IRQ masked and polls the
flag only while a handshake spins. About one second without a completed byte
inside a command, or ten seconds waiting for the next command, makes the
drive release the bus, restore zero page `$30-$35` and VIA1 (ACR, IER, T1
latches) and return to DOS, as `Q` does; under s4 it also restores the
CIA (CRA, timer A latch), VIA1 PA1/PA5 and clears the CIA's flags. The host restarts the monitor
transparently when a command follows a longer pause. A 1571 running at 2 MHz
halves both windows; pass `idle_s=WATCHDOG_IDLE_S / 2 * 0.9` to `Monitor`
there.

A `Nibbler` session is different: from `open` to `close` its parameters and
code occupy zero page `$60-$FF`, including DOS's listen and talk addresses
(`$77`/`$78`, compared with every ATN command byte). The 1541 and 1571
monitors keep DOS's values of both on the stack under `savesp` and put them
back on every exit (`Q`, the watchdogs), so DOS answers its device number
after leaving mid-session; the rest of `$60-$FF` stays the session's until
`close` or a reset. While a session holds the monitor (`Monitor.holding`), a
pause past the idle window or a failed command resets the bus and raises
`DriveLost`, naming the command and, for a `J`, the routine (`prep`, `read`,
`write`, `sense`, `stream`); the session then has nothing left to restore.
Host work that may outlast the idle window (alignment, comparison) runs after
`close`, as `pattern` does.

`close` puts VIA2 port B's motor, LED and density bits (`$6C`) back as `open`
read them, through prep. DOS keeps its motor's state in RAM (`$3E`, the drive
whose motor runs, `$FF` for none, and `$20`'s run bits), its job loop starts
the motor only when `$3E` names another drive, and only its own motor-off path
clears both. A motor stopped behind its back after a DOS read stays stopped and
the next read fails with `21, READ ERROR`. The 1581's `Mfm1581.close` puts CIA
port A's motor, LED and side bits back the same way.
