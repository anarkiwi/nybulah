; 1581 streaming capture (xum1541 firmware v12 framing): runs a list of WD177x
; commands and sends every byte the WD delivers out through the 8520 shift
; register as it arrives, with no host handshake, plus metadata with CLK
; asserted at the byte's bit 7 (the adapter samples CLK 4 to 14 cycles after
; the SDR write). Loaded at $0300 (512 bytes) and $0782 (the rest) in place
; of mfm_1581 and called through J of monitor_s4_1581, the head placed.
;
; List L (the "NYMS" tag + 4): up to four entries of four bytes, op $FF
; ends it; TMO follows it:
;   op   WD command (Read Address $C8, Read Sector $88, Read Track $E8), or
;        0: wait for the next rising index edge (type I status IP)
;   trk  track register for the command (restored at the end)
;   sec  sector register
;   rep  bits 6-0: times to run the entry (1-127); bit 7: sector + 1 each
; TMO counts timer B wraps allowed for a command or index wait.
; Returns A = the end code, or ST_NOGO when the host never asserted CLK;
; X = the entries started (commands issued and index waits), Y = the WD
; status at the return.
;
; Metadata (bit 7 clear, low bits 00, never $40-$4C outside the END family;
; then chunks %dddddd01 of 24 bit values, most significant first):
;   $04 START
;   $14 KEEP    queued every KEEP_PASSES passes of a wait loop, inside the
;               adapter's ADAPTER_GAP_US
;   $0C REC     after a command, 14 bytes packed into 19 chunks: stamps
;               t_first and t_end (5 bytes each), WD status, flags (bit 0:
;               forced out by the timeout), data byte count (lo, hi)
;   $1C INDEX   the stamp (5 bytes, 7 chunks) of a rising index edge
; A stamp is timer B wraps and timer B high at the last poll, then timer B
; high, low, high (nybulah.mfmstream.stamp_us turns it into microseconds).
;   $40 END   $44 END_TIMEOUT (the last REC was forced out)   $48 END_ATN
; A command's data bytes are contiguous in the stream; its REC counts them
; and follows them. Timer B low is read STAMP_LO cycles after the first
; byte's SDR write (t_first); t_end and INDEX are stamped a few
; instructions after the status read that saw the command end or the index.
;
; Rules, t = 0 at an SDR write (protocol.md):
; - SDR writes 40 or more cycles apart: the 8520's shifter is idle (it flags
;   a byte done within 39 on the 1571's 6526; ciaprobe_1581 measures it);
; - a WD byte is read from the data register within 41 cycles of its DRQ
;   (the WD drops it sooner than a byte time: docs/hardware.md), X carrying
;   it to its write;
; - CLK asserted 2 or more cycles before a metadata write, released 14 or
;   more after it and 2 or more before a data write;
; - metadata goes out between commands with the WD idle (plain), or before
;   a command's first DRQ one byte at a time (send), the status read at
;   most 31 cycles apart.
; Wraps are read from timer B itself: every wait polls the high byte, and
; bit 15 rising is a wrap (phase holds it from the last poll). ICR is not
; polled: an ICR read in the cycle before timer B underflows loses the
; flag (the 6526/8520 timer B bug). A stamp's own timer B reads resolve a
; wrap since the last poll (bit 15 risen against phase), which the next
; poll then counts. ICR bit 3 follows every byte; only finish waits for it.

        .include "mfm.inc"

M_START  = $04
M_REC    = $0C
M_KEEP   = $14
M_INDEX  = $1C
M_END    = $40
END_TIMEOUT = $44
END_ATN  = $48
ST_NOGO  = $FF
F_TIMEOUT = $01
QMASK    = $1F
; Maximum silence between bytes before the adapter times out.
ADAPTER_GAP_US = 20000
KEEP_PASSES = 256               ; kc wraps: a KEEP per 256 passes
.assert KEEP_PASSES = 256, error, "kc counts down from 0"
W0_PASS = 51                    ; cycles of the shortest w0 pass
; The longest pass that sends nothing (w0: the one queuing a KEEP; bwait: one
; queuing a KEEP and counting a wrap), which also bounds a sending pass up
; to its write and after it. Between two writes: KEEP_PASSES counted passes,
; one with a wrap that counts none, and the two writes' passes.
W0_LONG = 80
BW_LONG = 120
.assert (KEEP_PASSES + 2) * W0_LONG < ADAPTER_GAP_US * CPU_MHZ, error, "w0 keepalive"
.assert (KEEP_PASSES + 2) * BW_LONG < ADAPTER_GAP_US * CPU_MHZ, error, "bwait keepalive"
FORCE_WRAPS = 2                 ; mfm.inc WDIDLE's bound on busy after $D0
; Each complete Y countdown takes at least 256 passes of 13 cycles.
; The first countdown can start at any Y left by the shifter.
ATN_MAX_US = 29624
STOP_BATCHES = 2 + ATN_MAX_US * CPU_MHZ / (256 * 13)
PB_CLKIN = $04
STAMP_LO = 19                   ; write (or status read) -> timer B low read

qhead   = $30
kc      = $31                   ; wait passes left to the next KEEP (0: 256)
cnt     = $32                   ; data bytes of the command
phase   = $34                   ; timer B high at the last poll (bit 15)
wraps   = $35
qtail   = $36

        .org $0300

        jmp stream
        .byte "NYMS"
L:      .res 16
TMO:    .res 1
; phase then timer B into base + 1 .. base + 4, 31 cycles: the low byte
; read at 19 (STAMP_LO). base + 0 holds wraps, stored before with no poll
; in between.
.macro STAMP base
        lda phase
        sta base + 1
        lda CIA_TBHI
        sta base + 2
        lda CIA_TBLO
        sta base + 3
        lda CIA_TBHI
        sta base + 4
.endmacro

; Command A; A = its first valid status (mfm.inc WDISSUE).
wdcmd:  WDISSUE
        rts

; Force interrupt; A = the status once idle (mfm.inc WDIDLE), Y clobbered.
force:  lda #WD_FORCE
        jsr wdcmd
        WDIDLE
        rts


; Send one queued byte, the WD idle: CLK from 4 before the write to 26
; after (inside the shifter's 39); returns 40 after it.
plain:  ldy qhead
        ldx q,y
        iny
        tya
        and #QMASK
        sta qhead
        lda #PB_CLK | PB_FSDIR
        sta CIA_PB                      ; t = -4
        stx CIA_SDR                     ; t = 0
        ldy #4
:       dey
        bne :-
        lda #PB_FSDIR
        sta CIA_PB                      ; t = 26
        ldy #1
:       dey
        bne :-
        nop
        rts                             ; t = 40

; Before the command's first DRQ: ATN, wraps, one queued byte or a
; keepalive at a time; the status read every 31 cycles or less, a DRQ's
; byte read within 40 cycles of it (dl). A pass queuing a KEEP reads the
; status once more before it; a pass counting a wrap, or queuing a KEEP,
; goes on at w0b, whose read takes a DRQ's byte 9 cycles later.
        ALIGN4 1
w0:     WDOK
        lda WDSTAT                      ; 4     u = 4
        lsr                             ; 2
        and #ST_DRQ >> 1                ; 2     C: BUSY
        BR bne, dfirst                  ; 2
        BR bcc, wend                    ; 2     ended without data
        bit CIA_PB                      ; 4
        BR bmi, wabort                  ; 2
        lda CIA_TBHI                    ; 4
        eor phase                       ; 3
        BR bmi, wwrap                   ; 2     bit 15 changed
        WDOK
w0b:    lda WDSTAT                      ; 4     u = 31
        and #ST_DRQ                     ; 2
        BR bne, dfirst                  ; 2
        lda qhead                       ; 3
        cmp qtail                       ; 3
        BR bne, wsend                   ; 2
        dec kc                          ; 5
        BR bne, w0                      ; 3     u = 51: the next read at 55
        ldy qtail                       ; 3     put, inline: Y clobbered
        WDOK
        lda WDSTAT                      ; 4     u = 57
        and #ST_DRQ                     ; 2
        BR bne, dfirst                  ; 2
        lda #M_KEEP                     ; 2
        sta q,y                         ; 5
        iny                             ; 2
        tya                             ; 2
        and #QMASK                      ; 2
        sta qtail                       ; 3
        jmp w0b                         ; 3     u = 80: the next read at 84
wsend:  jmp send
; Bit 15 changed: the status first, then the new phase; a rise is a wrap.
wwrap:  WDOK
        lda WDSTAT                      ; 4     u = 32
        and #ST_DRQ                     ; 2
        BR bne, dfirst                  ; 2
        lda CIA_TBHI                    ; 4
        sta phase                       ; 3
        BR bpl, w0                      ; 3 / 2 u = 46: the next read at 50
        inc wraps                       ; 5
        dec tmo                         ; 6
        BR bne, w0b                     ; 3     u = 59: the next read at 63
        lda #0                          ; no data: the record spans the wait
        sta cnt
        jmp timeout
wabort: jmp abort

; The command ended with no data.
wend:   WDTEST
        lda WDSTAT
        sta stat
        jsr stampl
        jsr dup
        lda #0
        sta cnt
        jmp record

; first = last (a record without data spans its wait).
dup:    ldx #4
:       lda last,x
        sta first,x
        dex
        bpl :-
        rts


; First byte: read at once, written 11 cycles later (w0 reads the status 39
; or more cycles after send's write, so this write is 40 or more after it),
; then stamped; the next status read at 35 (38 after s4 and s28) takes a
; DRQ's byte 9 cycles later. The second DRQ comes a byte time (64) after the
; first, itself after the status read before the one that saw it: it waits
; at most 31 (dfirst), 37 (s4) or 27 (s28) for its data read.
        ALIGN4 1
dfirst: WDOK
        ldx WDDAT                       ; 4
        lda wraps                       ; 3
        sta first                       ; 4
        stx CIA_SDR                     ; 4     t = 0
dstamp: STAMP first                     ; 31
        ldy tmo                         ; 4     dl counts the timeout in Y
        WDOK
        lda WDSTAT                      ; 4     t = 35
        and #ST_DRQ                     ; 2
        BR bne, dx                      ; 2 / 3

; Data loop. A DRQ's byte is read within 41 cycles of it (the WD's window
; on hardware is over 41 and at most 56): every status read comes at most
; 41 - L after the last status or data read, L being its read's cycles to the
; data read (13 from dl, 9 from dw). From a write at t = 0 dl reads the
; status at 24, then every 28 cycles while no DRQ, ATN checked on each pass;
; a DRQ seen is written at 41 (at 40 from dw): writes are 40 or more apart.
; Timer B is polled after each write (not when the count carries) and on
; each dl pass; bit 15 changed reads the status again (dw) before taking the
; new phase, then the next read is at most 27 after it. A DRQ seen there
; leaves the phase to the next poll. A command's last byte may wait after
; BUSY clears, so DRQ is tested first. Y holds the timeout's wraps.
        .assert (* & 3) = 1, error, "dl alignment"
dl:     WDOK
        lda WDSTAT                      ; 4     t = 24
        lsr                             ; 2
        and #ST_DRQ >> 1                ; 2     C: BUSY
        BR bne, dd                      ; 3
        BR bcc, dend                    ; 2
        bit CIA_PB                      ; 4
        BR bmi, dabort                  ; 2
        lda CIA_TBHI                    ; 4
        eor phase                       ; 3
        BR bpl, dl                      ; 3     status every 28 cycles
dw:     WDOK
        lda WDSTAT                      ; 4     27 after dl's read
        and #ST_DRQ                     ; 2
        BR bne, dx                      ; 3
        lda CIA_TBHI                    ; 4
        sta phase                       ; 3
        BR bpl, dl                      ; 3 / 2 the next read 18 after
        inc wraps                       ; 5
        dey                             ; 2
        BR bne, dl                      ; 3     the next read 27 after
        jmp timeout
dd:     nop                             ; 2
dx:     WDOK
        ldx WDDAT                       ; 4     t = 37 (dl), 36 (dw)
        stx CIA_SDR                     ; 4     t = 41 (40) = 0
        inc cnt                         ; 5
        BR bne, dn                      ; 3 / 2
        inc cnt + 1                     ; 5
        nop                             ; 2
        bit $00                         ; 3
        jmp dl                          ; 3     t = 24
dn:     lda CIA_TBHI                    ; 4
        eor phase                       ; 3
        BR bmi, dc                      ; 2 / 3
        jmp dl                          ; 3     t = 24
dc:     nop                             ; 2
        jmp dw                          ; 3     t = 27
dabort: jmp abort

; The command ended: its status, the end stamp, its record, the next entry.
dend:   WDTEST
        lda WDSTAT
        sta stat
        jsr stampl
        jmp record

; Send one queued byte before the command's first DRQ (entered by jmp from
; w0, back by jmp): the status is read at -14 (DRQ: no send, the byte now),
; 4 and 28; a DRQ seen after the write has its byte read at 13 or 37 and
; written at 40 or 48. The next status read in w0 is at 39; a DRQ seen
; before the write reaches dfirst's read 12 cycles later.
        ALIGN4 2
send:   ldy qhead                       ; 3
        ldx q,y                         ; 4
        WDOK
        lda WDSTAT                      ; 4     t = -14
        and #ST_DRQ                     ; 2
        bne snow                        ; 2
        lda #PB_CLK | PB_FSDIR          ; 2
        sta CIA_PB                      ; 4     t = -4
        stx CIA_SDR                     ; 4     t = 0
        WDOK
        lda WDSTAT                      ; 4     t = 4
        and #ST_DRQ                     ; 2
        BR bne, s4                      ; 2
        iny                             ; 2
        tya                             ; 2
        and #QMASK                      ; 2
        sta a:qhead                     ; 4     t = 18
        lda #PB_FSDIR                   ; 2
        sta CIA_PB                      ; 4     t = 24: CLK released
        WDOK
        lda WDSTAT                      ; 4     t = 28
        and #ST_DRQ                     ; 2
        BR bne, s28                     ; 2
        jmp w0                          ; 3     t = 35
snow:   jmp dfirst
        ALIGN4 1
s4:     WDOK
        ldx WDDAT                       ; 4     t = 13
        lda #PB_FSDIR                   ; 2
        sta CIA_PB                      ; 4     t = 19: CLK released
        iny                             ; 2
        tya                             ; 2
        and #QMASK                      ; 2
        sta a:qhead                     ; 4
        lda wraps                       ; 3
        sta first                       ; 4
        stx CIA_SDR                     ; 4     t = 40
        jmp dstamp
        ALIGN4 1
s28:    WDOK
        ldx WDDAT                       ; 4     t = 37
        lda wraps                       ; 3
        sta first                       ; 4
        stx CIA_SDR                     ; 4     t = 48
        jmp dstamp

; count = the data bytes so far (cnt).
keepcnt:
        lda cnt
        sta count
        lda cnt + 1
        sta count + 1
        rts

; Force interrupt (fwait) or command A (cwait), then busy clear with
; housekeeping; C set on the timeout.
fwait:  lda #WD_FORCE
cwait:  jsr wdcmd
        lda #0
        ldx #ST_BUSY
        jmp bwait

; State at the end of the first block (nybulah.r1581.STATE_AT), cleared when
; the stream starts and readable after it ends, also over DOS M-R once the
; monitor has left: first is set by a command's first data byte (first and
; last by an index wait); stat holds
; the WD status read once valid after each command write until a record or
; the timeout replaces it; count is set by a record and by an ATN abort.
STATE_LEN = 20

        .res $0500 - STATE_LEN - *
state:
issued: .res 1
op:     .res 1
rep:    .res 1
lp:     .res 1
trksave: .res 1
sc:     .res 1
first:  .res 5                  ; wraps, phase, timer B high, low, high
last:   .res 5
stat:   .res 1                  ; the REC payload continues: status, flags,
flags:  .res 1                  ; count
count:  .res 2
REC_LEN = * - first
.assert * - state = STATE_LEN && * = $0500, error, "state block"
; Queued at once at most: a KEEP not yet sent, a REC, END.
.assert 1 + 1 + (8 * REC_LEN + 5) / 6 + 1 <= QMASK, error, "queue too short"


        .segment "CODE2"
        .org $0782

q:      .res QMASK + 1
        .assert >q = >(q + QMASK), error, "q crosses a page"
acc:    .res 1
bits:   .res 1
nb:     .res 1
py:     .res 1
sm:     .res 1
tmo:    .res 1                  ; wraps left of the timeout

; A rising timer B sign bit consumes a wrap. Z indicates timeout.
tick:   lda CIA_TBHI
        eor phase
        bpl :+
        eor phase
        sta phase
        bpl :+
        inc wraps
        dec tmo
        rts
:       lda #1
        rts

; Queue byte A; X and Y kept.
put:    sty py
        ldy qtail
        sta q,y
        iny
        tya
        and #QMASK
        sta qtail
        ldy py
        rts

; Queue X bytes from first + Y as six-bit chunks, most significant bit
; first, the last chunk padded with zeros.
pack:   lda #6
        sta bits
pbyte:  lda first,y
        sta sc
        lda #8
        sta nb
:       asl sc
        rol acc
        dec bits
        bne :+
        lda acc
        jsr chunk
        lda #6
        sta bits
:       dec nb
        bne :--
        iny
        dex
        bne pbyte
        lda bits
        cmp #6
        beq pret
:       asl acc
        dec bits
        bne :-
        lda acc
; Queue the low six bits of A as a chunk.
chunk:  asl
        asl
        ora #1
        jmp put
pret:   rts

; Queue a REC with flags A.
rec:    sta flags
        jsr keepcnt
        lda #M_REC
        jsr put
        ldy #0
        ldx #REC_LEN
        jmp pack

; The end stamp into last.
stampl: lda wraps
        sta last
        STAMP last
        rts

record: lda #0
        jsr rec
        jmp nextcmd

; Timeout: stop the WD, close its record, end the stream.
timeout:
        WDTEST
        lda WDSTAT
        sta stat
        lda #FORCE_WRAPS
        sta tmo
        jsr fwait
        jsr stampl
        lda cnt
        ora cnt + 1
        bne :+
        jsr dup
:       lda #F_TIMEOUT
        jsr rec
        lda #END_TIMEOUT
        jmp finish

abort:  jsr keepcnt
        jsr force
        lda #END_ATN
        jmp finish

; Wait until the WD status masked by X reads A, with w0's housekeeping (the
; WD idle): C clear on a match, set once the timeout ran out; ATN leaves
; through abort without returning.
bwait:  sta sc
        stx sm
bw:     bit CIA_PB
        bmi bab
        jsr tick
        sec
        beq bret
        lda qhead
        cmp qtail
        beq :+
        jsr plain
        jmp bw
:       dec kc
        bne :+
        lda #M_KEEP
        jsr put
:       WDTEST
        lda WDSTAT
        and sm
        cmp sc
        bne bw
        clc
bret:   rts
bab:    pla
        pla
        jmp abort

; An idle force interrupt freezes IP in the type I status until a type I
; command runs, so the wait first seeks to the track register's own value
; (no step pulse; mfm.s status1).
index:  jsr fwait
        bcs itmo
        WDTEST
        lda WDTRK
        WDTEST
        sta WDDAT
        lda #WD_SEEK
        jsr cwait
        bcs itmo
        lda #0
        ldx #ST_IP
        jsr bwait
        bcs itmo
        lda #ST_IP
        tax
        jsr bwait
        bcs itmo
        jsr stampl
        jsr dup
        lda #M_INDEX
        jsr put
        ldy #0
        ldx #5
        jsr pack
        jmp nextcmd
itmo:   jmp timeout

stream: lda #0
        sta qhead
        sta qtail
        sta wraps
        sta kc                          ; KEEP_PASSES passes to the first KEEP
        ldx #STATE_LEN - 1
:       sta state,x
        dex
        bpl :-
        lda CIA_TBHI
        sta phase
        WDTEST
        lda WDTRK
        sta trksave
        lda TMO
        sta tmo
:       lda CIA_PB                      ; host go: CLK
        and #PB_CLKIN
        bne :+
        jsr tick
        bne :-
        lda #ST_NOGO
        pha
        jmp reply
:       lda CIA_PB
        ora #PB_FSDIR
        sta CIA_PB
        lda #CRA_START | CRA_SPOUT      ; output, input, output (spout_patch)
        sta CIA_CRA
        lda #CRA_START
        sta CIA_CRA
        lda #CRA_START | CRA_SPOUT
        sta CIA_CRA
        lda #M_START
        jsr put
        jmp next

; Flush the queue with the WD idle, then the entry again or the next one.
flush:  lda qhead
        cmp qtail
        beq :+
        jsr plain
        jmp flush
:       rts
nextcmd:
        jsr flush
        lda rep
        bne again
        lda lp
        clc
        adc #4
        sta lp
next:   ldy lp
        lda L,y
        cmp #$FF
        beq done
        sta op
        lda L + 3,y
        and #$7F
        sta rep
again:  dec rep
        inc issued
        lda TMO
        sta tmo
        lda #1
        sta cnt
        lda #0
        sta cnt + 1
        ldy lp
        lda op
        bne :+
        sta cnt
        jmp index
:       lda L + 1,y
        WDTEST
        sta WDTRK
        lda L + 2,y
        WDTEST
        sta WDSEC
        lda L + 3,y
        bpl :+
        tya
        tax
        inc L + 2,x
:       lda op
        jsr wdcmd
        sta stat                        ; the status once valid, until the end
        jmp w0

done:   lda #M_END
; Queue A, send everything, wait until the last byte is out, input mode,
; drivers in, CLK released, then ATN and DATA released, track register back;
; A = the end code. After END_ATN (the adapter's stop) DATA stays released
; under ATN (ATNA clear keeps the gate off): DOS drives the ATN woke wait for
; DATA released with no ATN check (1541 $FF20), and one still waiting when ATN
; is released holds DATA through its own gate until reset.
finish: pha
        jsr put
        jsr flush
        ldy #0
:       lda CIA_ICR
        and #ICR_SP
        bne :+
        dey
        bne :-
:       lda #CRA_START
        sta CIA_CRA
        lda CIA_PB
        and #<~(PB_FSDIR | PB_CLK)
        sta CIA_PB
        ldx #STOP_BATCHES
:       lda CIA_PB
        and #PB_ATN | PB_DATA_IN
        beq :+
        dey
        bne :-
        dex
        bne :-
:       lda trksave
        WDTEST
        sta WDTRK
reply:  ldx issued
        WDTEST
        ldy WDSTAT
        pla
        rts
