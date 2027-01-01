; Streaming capture for a 1571 at 2 MHz under monitor_s4,
; loaded at $0300 in place of the seek build of track.s (whose prep
; placed the head) and called there through J; its ZPCODE segment, the
; parameters and the byte loop, goes to zero page at ZPBASE (the host saves
; and restores $60-$FF around a session, and writes ticks and revs after
; loading it). Each byte ready goes out through the CIA shift register with no
; host handshake; metadata goes out the same way with CLK asserted at its
; bit 7, where the adapter samples it. Values (never $00):
;
;   %tttttt01  SYNC_START  t = T2 bits 7-2 when SYNC was seen low; written
;                          from nw, so exactly the bytes before it precede it
;   %tttttt10  SYNC_CONT   t = T2 bits 7-2; sync timestamps < 256 cycles apart
;   %tttttt11  SYNC_END    t = T2 bits 7-2 when SYNC was seen high again;
;                          may follow later bytes and metadata, never another
;                          SYNC_END, so it ends the oldest open sync
;   $04 START  $08 INDEX (rising edge)  $40 END  $44 END_NOINDEX  $48 END_ATN
;
; Parameters: revs (stop at that rising index edge), ticks (VIA1 T1 periods
; without an index edge before END_NOINDEX). Returns A = the END value sent,
; or ST_SLOW (not at 2 MHz) or ST_NOGO (no host go) without streaming; X =
; the WD1770 status read at the start, Y = the index level (bit 1) at the end.
; The index is WD1770 status bit 1, live in type I status, which track.s's
; prep (always run before) leaves; every WD access keeps the DOS's address
; rule (wdtest.inc).
;
; The index poll, the metadata slot and their state run in zero page: pm,
; pm2, ilev and ticks are operands of immediates the loop reads, stored with
; zero page writes; timed branches never cross a page (BR).
;
; Rules, t = 0 at an SDR write (protocol.md derives them):
; - a write follows the previous one by SR_PERIOD (40) or more cycles, or by
;   the shifter's ICR flag: the shifter is idle;
; - a waiting byte is read at the first V sample after a write and held in X
;   until its write; X and the VIA latch are the only buffers;
; - every path from a write reaches a V sample soon enough that a byte is
;   read, and V cleared, before the next one lands: one landing between a
;   read and its clv is lost (protocol.md, Margins);
; - due metadata goes at the first write with no byte waiting, ahead of a
;   byte arriving after that write (held in X), so a run of back-to-back
;   bytes never holds it, nor the index poll that waits for it (pwo);
;   SYNC_START and SYNC_CONT go at once, as no byte can be waiting for them;
; - CLK changes 14 or more cycles after a write and 2 or more before the
;   next write: the adapter samples it 4 to 14 cycles after a write.
;
; Cycles: instructions at their first cycle, writes at their write cycle.
;   nw   V at 0 and 6 of 15, SYNC at 5; entered 28+ after a write; writes 12
;        cycles after the bvs that sees V; ATN and T1 every 256 idle polls.
;   pwo  after a write from nw: due metadata at 41; else the index: no
;        change or a falling edge -> nw at 28, a rising edge -> nw at 42;
;        every 256th byte ATN and T1 -> nw at 38 (49 after a T1 period).
;   pwb  after a timed write: V at 1 -> read, write at 40; due metadata at
;        46; V at 27 -> write at 42; else nw at 32.
;   pwm  due metadata: a byte seen by V at 11, 17 or 21 (+5 from pwb) is read
;        and held while the metadata goes at 41, 41 or 45, then written 40
;        after it (mh); else the metadata at 41.
;   mpw  after metadata (entered at 6): V at 6 -> read, write at 45; else
;        CLK released at 24, V at 28 -> write at 43, else nw at 33; entered
;        at 4 (after ee, sx) all 2 earlier.

        .setcpu "6502"
        .include "cbm1571.inc"

; A branch whose cycle count is part of a timing table: no page crossing.
.macro BR op, target
        op target
        .assert >* = >(target), error, "timed branch crosses a page"
.endmacro

IEC      = VIA1_PB
T1CL     = VIA1_T1CL
IFR1     = VIA1_IFR
VIA1PA_NH = VIA1_PANH
CLK_IN   = VIA1_PB_CLK_IN
CLK_OUT  = VIA1_PB_CLK_OUT
IRQ_T1   = VIA1_IFR_T1
PA_FSDIR = VIA1_PA_FSDIR
PA_2MHZ  = VIA1_PA_2MHZ
CRA_START = CIA_CRA_START
CRA_SPOUT = CIA_CRA_SPOUT
ICR_SP   = CIA_ICR_SP

M_SSTART = $01
M_SCONT  = $02
M_SEND   = $03
M_START  = $04
M_INDEX  = $08
M_END    = $40
END_NOINDEX = $44
END_ATN  = $48

ST_SLOW  = $10
ST_NOGO  = $11

SR_PERIOD = 40
SYNC_POLLS = 3                  ; SYNC polls per run, 11 cycles apart

VIA2PB   = VIA2_PB
VIA2PA   = VIA2_PA
PCR2     = VIA2_PCR
T2CL     = VIA1_T2CL
WD       = WD_STATUS
WD_INDEX = WD_ST_INDEX
PCR_SOE_MASK = $F1
PCR_SOE_OFF  = $0C
PCR_READ_SOE = $EE

ZPBASE   = $60                  ; nibbler.STREAM_ZP

        .include "wdtest.inc"
        .include "jatn.inc"

        .segment "ZPCODE": zeropage

revs:   .res 1                  ; parameter, written by the host
tmo:    .res 1
cnt:    .res 1
.assert revs = ZPBASE, error, "revs is the host's STREAM_ZP"

; Z set when a VIA1 T1 period passed and tmo ran out.
tick:   lda IFR1
        and #IRQ_T1
        eor #IRQ_T1
        bne :+                          ; no period: Z clear
        lda T1CL
        dec tmo
:       rts

; Byte ready (or SYNC low); entered 28 or more cycles after a write. Every
; 256 polls without either (no disk turning) ATN and T1 are checked.
nw:     BR bvs, nv
        lda VIA2PB
        BR bvs, nv
        BR bpl, nws
        dex
        BR bne, nw
        jmp pws
nws:    jmp ss
nv:     ldx VIA2PA
        clv
        stx CIA_SDR                     ; t = 0
pwo:    lda #0                          ; pm
pm      = pwo + 1                       ; due metadata, then a second (pm2)
        BR bne, pwm                     ; due metadata
        WDOK
        lda WD
        eor #0                          ; ilev
ilev    = * - 1
        and #WD_INDEX
        BR bne, pwe
        dec cnt
        BR beq, pws
        BR bne, :+                      ; 3 cycles, V untouched
:       BR bne, nw                      ; 28

; Every 256 bytes from nw (nw at 38, 49 after a T1 period), or 256 idle
; polls: ATN and the no-index timeout.
pws:    lda IEC
        BR bmi, pwa
        lda IFR1
        and #IRQ_T1
        BR beq, nw
        lda T1CL
        dec tmo
        BR bne, nw
        jmp lost
pwa:    jmp abort

; Index level changed (A = WD_INDEX): toggle it; a rising edge makes INDEX
; due (pm is clear here), restarts the no-index timeout and ends at the last
; revolution.
pwe:    eor ilev
        sta ilev
        BR beq, nwf                     ; falling edge
        lda #M_INDEX
        sta pm
        lda #0                          ; ticks
ticks   = * - 1
        sta tmo
        dec revs
        BR bne, nw                      ; 42
        jmp last
nwf:    BR beq, nw                      ; 28

; Due metadata at 41 (46 from pwb), CLK at 16; a byte seen by V at 11, 17 or
; 21 is held (C set) while the metadata goes at 41, 41 or 45, then written 40
; after it (mh). All +5 from pwb.
pwm:    ldy pm
        lda #CLK_OUT
        BR bvs, ph                      ; t = 11
        sta IEC                         ; t = 16
        BR bvs, pv                      ; t = 17
        nop
        BR bvs, pv                      ; t = 21
        clc
        BR bcc, pvm
ph:     sta IEC                         ; t = 17
        nop
pv:     ldx VIA2PA
        clv
        sec
pvm:    lda #0                          ; pm2
pm2     = pvm + 1
        sta pm
        lda #0
        sta pm2
        sty CIA_SDR                     ; t = 41
        BR bcs, mh
        jmp mpw
mh:     BR bcs, :+                      ; the held byte: CLK released at 36,
:       jmp ee2                         ; written at 40, mpw at 44

.assert * <= $0100, error, "ZPCODE past zero page"

        .segment "CODE"

        jmp stream
ticksp: .res 1                          ; parameter, written by the host
tse:    .res 1
wst:    .res 1


; The timed paths after a write (no self-modified operands).
; Write of the byte in X, 42 or more cycles after the previous write.
tv:     stx CIA_SDR                     ; t = 0
pwb:    BR bvs, ee                      ; t = 1
        lda pm
        BR beq, :+
        jmp pwm                         ; 11
:       ldy #3
:       dey
        BR bne, :-
        nop
        BR bvs, bl                      ; t = 27
        jmp nw                          ; 32
bl:     ldx VIA2PA
        clv
        jmp tv                          ; 42 (43 from mpw)

; After metadata (entered at 6, at 4 from ee and sx): the waiting byte, CLK
; released, as pwb.
mpw:    BR bvs, ee                      ; t = 6
        lda #0
        ldy #2
:       dey
        BR bne, :-
        sta IEC                         ; t = 24
        jmp *+3                         ; 3 cycles, V untouched
        BR bvs, bl                      ; t = 28
        jmp nw                          ; 33
; A byte already waiting after a write (pwb at 1, mpw at 4 or 6): read it
; now and write it 37 after the read (40 after a write from pwb), releasing CLK
; 4 before; mpw then takes the next (no metadata until a write finds no byte
; waiting). ee2: the byte held across metadata, written 40 after it.
ee:     ldx VIA2PA
        clv
ee2:    lda #0
        ldy #4
:       dey
        BR bne, :-
        sta IEC
        stx CIA_SDR                     ; t = 0
        jmp mpw
        .byte $EA                       ; WD accesses below off addresses ending in 00


stream: lda VIA1PA_NH
        and #PA_2MHZ
        bne :+
        lda #ST_SLOW
        rts
:       WDOK
        lda WD
        sta wst
        ldy #0
        sty pm
        sty pm2
        and #WD_INDEX
        sta ilev
        lda PCR2
        ora #PCR_READ_SOE
        sta PCR2
        lda ticksp
        sta ticks
        sta tmo
gw:     lda IEC                         ; host go: CLK
        and #CLK_IN
        bne :+
        jsr tick
        bne gw
        lda #ST_NOGO
        jmp done
:       lda VIA1PA_NH
        ora #PA_FSDIR
        sta VIA1PA_NH
        lda #CRA_START | CRA_SPOUT
        sta CIA_CRA
        lda #M_START
        jsr meta
        lda ticks
        sta tmo
        clv
        jmp nw

; Metadata byte A 45 or more cycles after any write, CLK released at 16.
meta:   sta tse
        ldy #SR_PERIOD / 5 + 1
:       dey
        bne :-
        ldx #CLK_OUT
        stx IEC
        sta CIA_SDR                     ; t = 0
        ldy #2
:       dey
        bne :-
        lda #0
        sta IEC                         ; t = 16
        rts

; SYNC low, from nw (no byte waiting, shifter idle): SYNC_START; SYNC polled
; every 11 cycles until high, with T1, the index and SYNC_CONT whenever the
; last metadata byte is out; due metadata waits for the bytes after the sync.
; CLK stays asserted.
ss:     lda T2CL
        and #$FC
        ora #M_SSTART
        sta tse
        lda #CLK_OUT
        sta IEC
        lda CIA_ICR                     ; the flag a data byte left
        lda tse
        sta CIA_SDR                     ; t = 0
sp:     ldy #SYNC_POLLS
:       lda VIA2PB
        bmi se
        dey
        BR bne, :-
        lda IEC
        bmi sab
        lda IFR1
        and #IRQ_T1
        beq :+
        lda T1CL
        dec tmo
        bne :+
        jmp lost
:       lda VIA2PB
        bmi se
        WDOK
        lda WD
        eor ilev
        and #WD_INDEX
        beq :+
        jsr edge                        ; INDEX due
:       lda VIA2PB
        bmi se
        lda CIA_ICR
        and #ICR_SP
        beq sp                          ; last metadata byte still going out
        lda T2CL
        and #$FC
        ora #M_SCONT
        tax
        lda VIA2PB
        bmi sxi                         ; the ICR read took the flag
        stx CIA_SDR                     ; t = 0
        jmp sp

sab:    jmp abort

; SYNC high: stamp, then wait for the shifter, reading a byte that arrives
; meanwhile. A byte (held or waiting) goes first and SYNC_END becomes due, as
; it does behind due metadata, so SYNC_ENDs keep their order.
sxi:    lda T2CL                        ; the shifter is idle
        and #$FC
        ora #M_SEND
        sta tse
        ldy #0
        bvc sx
        ldx VIA2PA                      ; the first byte after the sync
        clv
        iny
        bne sx
se:     lda T2CL                        ; 7 (8) cycles after the SYNC read
        and #$FC
        ora #M_SEND
        sta tse
        ldy #0
sw:     bvc :+
        ldx VIA2PA                      ; the first byte after the sync
        clv
        iny
:       lda CIA_ICR
        and #ICR_SP
        beq sw
sx:     lda tse
        dey
        beq sxd                         ; a byte held
        bvs sxh                         ; a byte waiting
        ldx pm
        bne sxm                         ; due metadata first
        sta CIA_SDR                     ; t = 0
        jmp mpw
sxh:    ldx VIA2PA
        clv
sxd:    ldy pm                          ; the byte, then SYNC_END due
        bne :+
        sta pm
        BR beq, sxb
:       sta pm2
sxb:    ldy #0
        sty IEC
        jmp tv
sxm:    ldy pm2                         ; the oldest due metadata, SYNC_END
        bne :+                          ; behind it
        sta pm
        BR beq, sxw
:       sty pm
        sta pm2
sxw:    stx CIA_SDR                     ; t = 0
        jmp mpw

; Index level changed (A = the change): toggle it; on a rising edge make INDEX
; due, restart the no-index timeout and end at the last revolution.
edge:   eor ilev
        sta ilev
        beq :+
        lda #M_INDEX
        jsr due
        lda ticks
        sta tmo
        dec revs
        bne :+
        pla
        pla
        jmp last
:       rts

; Metadata A due, behind any already due; X kept.
due:    ldy pm
        bne :+
        sta pm
        rts
:       sta pm2
        rts


abort:  pla                             ; the J returns to the monitor's
        clc                             ; ATN release (jatn.inc)
        adc #J_ATN
        tax
        pla
        adc #0
        pha
        txa
        pha
        lda #END_ATN
        bne end
lost:   lda #END_NOINDEX
        bne end
last:   lda #M_INDEX
        jsr meta
        lda #M_END
end:    jsr meta
        lda CIA_ICR
:       lda CIA_ICR                     ; END out
        and #ICR_SP
        beq :-
        lda #CRA_START
        sta CIA_CRA
        lda VIA1PA_NH
        and #<~PA_FSDIR
        sta VIA1PA_NH
        lda tse
done:   pha
        lda PCR2
        and #PCR_SOE_MASK
        ora #PCR_SOE_OFF
        sta PCR2
        ldx wst
        ldy ilev
        pla
        rts
