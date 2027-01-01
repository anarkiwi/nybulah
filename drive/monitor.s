; Resident burst monitor for 1541 (XB), 1571 and 1581 (SRQ).
;
; VIA1 port B ($1800): PB0 DATA in, PB1 DATA out, PB2 CLK in, PB3 CLK out,
; PB4 ATNA, PB7 ATN in. ATNA must equal ATN in or the drive pulls DATA.
; -D M1581=1 builds for a 1581: the same bits are 8520 CIA port B ($4001),
; whose ATN acknowledge gate pulls DATA only for ATNA = 1 with ATN asserted
; (schematic 252380 sheet 3, U7), and PB5 turns the fast serial drivers.
;
; Command framing and checksums are defined in burst.inc.
;
; Watchdog: VIA1 T1 free-runs with IRQs masked, polled through IFR bit 6 only
; inside WAIT spin loops. WD_MS without a byte of progress inside a command,
; or WD_IDLE_MS waiting for the next command, makes the drive release the
; bus, restore zero page and VIA1, and return to DOS exactly like 'Q'. The
; 1571 in 2 MHz mode halves both.
; On a 1581 (2 MHz) the CIA does it: timer A runs at latch 1 (continuous)
; and timer B counts its underflows from $FFFF, a wrap every TB_PERIOD
; cycles; WAIT polls ICR bit 7, which the DOS's mask (dskint: $9A) and the
; $82 written on entry raise for timer B. Any enabled flag (ATN edge, shift
; register byte) also counts a tick. Entry saves CRA, CRB and both timer
; latches; every exit restores them and reads ICR.

        .export start

.ifdef M1581
        .include "cbm1581.inc"
DATA_OUT = CIA_PRB_DATA_OUT
CLK_IN   = CIA_PRB_CLK_IN
CLK_OUT  = CIA_PRB_CLK_OUT
ATNA     = CIA_PRB_ATNA
IEC      = CIA_PRB
CRA_START = CIA_CRA_START
CRX_LOAD = CIA_CRA_LOAD
CRB_TA   = CIA_CRB_TA           ; CRB bits 6-5 = 10: count timer A underflows
ICR_SET  = CIA_ICR_SET
ICR_TB   = CIA_ICR_TB
FSDIR    = CIA_PRB_FSDIR
CLOCK_HZ = 2000000
TB_PERIOD = 2 * $10000          ; timer A latch 1: an underflow every 2 cycles
WD_MS    = 1000
WD_TICKS = (CLOCK_HZ / 1000 * WD_MS + TB_PERIOD - 1) / TB_PERIOD
WD_IDLE_MS = 10000
WD_IDLE_TICKS = CLOCK_HZ / 1000 * WD_IDLE_MS / TB_PERIOD
.else
        .include "cbm1571.inc"
DATA_OUT = VIA1_PB_DATA_OUT
CLK_IN   = VIA1_PB_CLK_IN
CLK_OUT  = VIA1_PB_CLK_OUT
ATNA     = VIA1_PB_ATNA
IEC      = VIA1_PB
VIA1PA   = VIA1_PA
T1CL     = VIA1_T1CL
T1CH     = VIA1_T1CH
T1LL     = VIA1_T1LL
T1LH     = VIA1_T1LH
ACR      = VIA1_ACR
IFR      = VIA1_IFR
IER      = VIA1_IER

ACR_T1_FREERUN = VIA1_ACR_T1_FREERUN
IRQ_T1   = VIA1_IFR_T1
LSNADR   = $77                  ; DOS's listen and talk addresses: a session's
TLKADR   = $78                  ; zero page covers them
ATNPND   = $7C                  ; DOS's ATN pending flag, set by its CA1 handler

ACK_HELD = ATNA
CLOCK_HZ = 1000000
WD_MS    = 1000
WD_CYCLES = CLOCK_HZ / 1000 * WD_MS
WD_TICKS = WD_CYCLES / $10000 + 1
WD_PERIOD = WD_CYCLES / WD_TICKS
WD_LATCH = WD_PERIOD - 2                ; free-run period is latch + 2
WD_IDLE_MS = 10000
WD_IDLE_TICKS = CLOCK_HZ / 1000 * WD_IDLE_MS / WD_PERIOD
.endif
.assert WD_IDLE_TICKS < 256, error, "idle ticks must fit a byte"

ptr     = $30
len     = $32
tmp     = $34
zpsize  = 7

; Restart the no-progress budget (wdload ticks). Clobbers A.
.macro WDRESET
        lda wdload
        sta wdcnt
.endmacro

; Spin until `ready` (a branch mnemonic) is taken after the test sequence
; t1..t3, polling the watchdog on every miss. Preserves A, X and Y.
.macro WAIT ready, t1, t2, t3
        .local spin, done
spin:   t1
.ifnblank t2
        t2
.endif
.ifnblank t3
        t3
.endif
        ready done
.ifdef M1581
        bit CIA_ICR
        bpl spin
.else
        bit IFR
        bvc spin
.endif
        jsr wdtick
        bne spin
done:
.endmacro

        .segment "CODE"
        .org $0500                      ; absolute, so loops can be page-fitted

start:  sei
.ifndef M1581
        lda LSNADR                      ; under savesp, back at every exit
        pha
        lda TLKADR
        pha
.endif
        tsx
        stx savesp
        ldx #zpsize - 1
:       lda ptr,x
        sta zpsave,x
        dex
        bpl :-
.ifdef M1581
        jsr ciasave
.else
        lda ACR
        sta viasave
        lda IER
        sta viasave+1
        lda T1LL
        sta viasave+2
        lda T1LH
        sta viasave+3
        lda #IRQ_T1
        sta IER
        lda viasave
        and #$3F
        ora #ACR_T1_FREERUN
        sta ACR
        lda #<WD_LATCH
        sta T1CL
        lda #>WD_LATCH
        sta T1CH
.endif
        lda #WD_TICKS
        sta wdload
        WDRESET
        jsr open
        jmp loop

exit:   ldx savesp
        txs
.ifdef M1581
        lda #CRA_START                  ; serial input before the drivers turn in
        sta CIA_CRA
        jsr ciarest
        lda #ATNA
.else
        lda #$00
.endif
        sta IEC
        ldx #zpsize - 1
:       lda zpsave,x
        sta ptr,x
        dex
        bpl :-
.ifndef M1581
        lda viasave+2
        sta T1LL
        lda viasave+3
        sta T1LH
        lda viasave
        sta ACR
        bit T1CL                ; clear T1 flag
.ifdef M1571
        jsr ciarest
.endif
        lda viasave+1
        sta IER                 ; re-enables what was enabled (bit 7 reads 1)
        lda VIA1PA              ; clear CA1 (ATN) flag
        bit IEC                 ; an ATN already asserted lost its edge: flag
        bpl :+                  ; it as DOS's CA1 handler does
        inc ATNPND
:
        pla
        sta TLKADR
        pla
        sta LSNADR
.endif
        cli
        rts

; One T1 period elapsed inside WAIT: ack it, expire after wdload ticks.
; Returns with Z clear; preserves A, X and Y.
wdtick:
.ifndef M1581
        bit T1CL
.endif
        dec wdcnt
        beq exit
        rts

.ifdef M1581
; Save CRA, CRB and both timer latches (each force-loaded into its stopped
; counter and read back), then timer A at latch 1 in continuous mode with
; serial input, timer B counting its underflows from $FFFF, and timer B in
; the ICR mask.
ciasave:
        lda CIA_CRA
        sta ciasave_
        lda CIA_CRB
        sta ciasave_ + 1
        ; Clear partial peer traffic by changing serial direction with timers stopped.
        lda #CRX_LOAD | CRA_SPOUT       ; CRB selects timer A underflows
        sta CIA_CRA
        sta CIA_CRB
        ldx #3
:       lda CIA_TALO,x
        sta ciasave_ + 2,x
        dex
        bpl :-
        lda #1
        sta CIA_TALO
        stx CIA_TBLO                    ; X = $FF
        stx CIA_TBHI
        inx
        stx CIA_TAHI
        lda #CRA_START | CRX_LOAD
        sta CIA_CRA
        lda #CRA_START | CRX_LOAD | CRB_TA
        sta CIA_CRB
        lda #ICR_SET | ICR_TB
        sta CIA_ICR
        rts

; Stop both timers, put the latches back (the stopped counters load them),
; restore CRA and CRB, then read ICR so DOS sees no stale flag.
ciarest:
        lda #0
        sta CIA_CRA
        sta CIA_CRB
        tax
:       lda ciasave_ + 2,x              ; low byte first: the high write loads
        sta CIA_TALO,x
        inx
        cpx #4
        bne :-
        lda ciasave_
        sta CIA_CRA
        lda ciasave_ + 1
        sta CIA_CRB
        bit CIA_ICR
        rts
.endif

.if .defined(M1571) .or .defined(M1581)
        .include "proto_srq.inc"
.else
        .include "proto_xb.inc"
.endif

zpsave: .res zpsize
viasave: .res 4                 ; ACR, IER, T1 latch lo/hi
regs:   .res 3
.assert regs & (XB_BURST - 1) <= XB_BURST - 3, error, "regs crosses a burst"
savesp: .res 1
wdcnt:  .res 1
wdload: .res 1
.ifdef M1581
ciasave_: .res 6                ; CRA, CRB, timer A and B latches
.elseif .defined(M1571)
ciasave: .res 4                 ; CRA, timer A latch lo/hi, VIA1 port A
.endif
