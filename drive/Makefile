OUT ?= ../nybulah/drivecode
TRACK_MODELS := 1541 1571
TRACK_BASE := 0300
PASSPG_1541 := 9F
PASSPG_1571 := 7F
MFM := $(if $(wildcard mfm.s),mfm) $(if $(wildcard mfmstream.s),mfmstream)
MONITORS := $(OUT)/monitor_xb.bin $(OUT)/monitor_s4.bin $(OUT)/monitor_s4_1581.bin
BINS := $(MONITORS) \
	$(TRACK_MODELS:%=$(OUT)/track_%.bin) \
	$(OUT)/sense_1571.bin $(OUT)/seek_1571.bin $(OUT)/stream_1571.bin \
	$(OUT)/tss_1571.bin \
	$(OUT)/sdrgap.bin $(OUT)/sdrgap_1581.bin $(OUT)/ipprobe_1581.bin $(OUT)/rtpoll_1581.bin \
	$(MFM:%=$(OUT)/%_1581.bin) $(OUT)/ramtest_10.bin $(OUT)/ramtest_11.bin \
	$(OUT)/vicerx_c128.bin

all: $(BINS)

$(BINS): cbm1571.inc cbm1581.inc

$(OUT)/monitor_s4.bin: MONITOR_FLAGS = -D M1571=1
$(OUT)/monitor_s4_1581.bin: MONITOR_FLAGS = -D M1581=1
$(OUT)/monitor_xb.bin: proto_xb.inc
$(OUT)/monitor_s4.bin $(OUT)/monitor_s4_1581.bin: proto_srq.inc
$(MONITORS): monitor.s drive.cfg burst.inc jatn.inc
	ca65 -t none $(MONITOR_FLAGS) -o $(@:.bin=.o) monitor.s
	ld65 -C drive.cfg -o $@ $(@:.bin=.o)
	rm -f $(@:.bin=.o)

$(OUT)/sdrgap_1581.bin: sdrgap.s
	ca65 -t none -D M1581=1 -o $(OUT)/sdrgap_1581.o $<
	ld65 -t none -S '$$0300' -o $@ $(OUT)/sdrgap_1581.o
	rm -f $(OUT)/sdrgap_1581.o

$(OUT)/ipprobe_1581.bin: ipprobe.s mfm.inc wdtest.inc
	ca65 -t none -o $(OUT)/ipprobe_1581.o $<
	ld65 -t none -S '$$0300' -o $@ $(OUT)/ipprobe_1581.o
	rm -f $(OUT)/ipprobe_1581.o

$(OUT)/rtpoll_1581.bin: rtpoll.s mfm.inc wdtest.inc
	ca65 -t none -o $(OUT)/rtpoll_1581.o $<
	ld65 -t none -S '$$0300' -o $@ $(OUT)/rtpoll_1581.o
	rm -f $(OUT)/rtpoll_1581.o

$(OUT)/sdrgap.bin: sdrgap.s
	ca65 -t none -o $(OUT)/sdrgap.o $<
	ld65 -t none -S '$$0300' -o $@ $(OUT)/sdrgap.o
	rm -f $(OUT)/sdrgap.o

$(OUT)/%_1581.bin: %.s mfm.cfg mfm.inc wdtest.inc
	ca65 -t none -o $(OUT)/$*_1581.o $<
	ld65 -C mfm.cfg -o $@ $(OUT)/$*_1581.o
	rm -f $(OUT)/$*_1581.o

$(OUT)/ramtest_%.bin: ramtest.s
	ca65 -t none -o $(OUT)/ramtest_$*.o $<
	ld65 -t none -S '$$$*00' -o $@ $(OUT)/ramtest_$*.o
	rm -f $(OUT)/ramtest_$*.o

$(OUT)/vicerx_c128.bin: vicerx.s
	ca65 -t none -o $(OUT)/vicerx_c128.o $<
	ld65 -t none -S '$$1300' -o $@ $(OUT)/vicerx_c128.o
	rm -f $(OUT)/vicerx_c128.o

$(OUT)/track_%.bin: track.s track.cfg wdtest.inc
	ca65 -t none -D MODEL=$* -o $(OUT)/track_$*.o $<
	ld65 -C track.cfg -S '$$$(TRACK_BASE)' -D PASSPG='$$$(PASSPG_$*)' -o $@ $(OUT)/track_$*.o
	rm -f $(OUT)/track_$*.o

$(OUT)/seek_1571.bin: track.s track.cfg wdtest.inc
	ca65 -t none -D MODEL=1571 -D SEEK=1 -o $(OUT)/seek_1571.o $<
	ld65 -C track.cfg -S '$$$(TRACK_BASE)' -D PASSPG='$$$(PASSPG_1571)' -o $@ $(OUT)/seek_1571.o
	rm -f $(OUT)/seek_1571.o

$(OUT)/stream_1571.bin: stream.s stream.cfg wdtest.inc jatn.inc
	ca65 -t none -o $(OUT)/stream_1571.o $<
	ld65 -C stream.cfg -S '$$$(TRACK_BASE)' -o $@ $(OUT)/stream_1571.o
	rm -f $(OUT)/stream_1571.o

$(OUT)/tss_1571.bin: tss.s tss.cfg wdtest.inc
	ca65 -t none -o $(OUT)/tss_1571.o $<
	ld65 -C tss.cfg -S '$$$(TRACK_BASE)' -o $@ $(OUT)/tss_1571.o
	rm -f $(OUT)/tss_1571.o

$(OUT)/sense_1571.bin: sense.s sense.cfg
	ca65 -t none -o $(OUT)/sense_1571.o $<
	ld65 -C sense.cfg -S '$$6000' -o $@ $(OUT)/sense_1571.o
	rm -f $(OUT)/sense_1571.o

clean:
	rm -f $(OUT)/monitor_*.bin $(OUT)/track_*.bin $(OUT)/sense_*.bin $(OUT)/tss_*.bin $(OUT)/stream_*.bin $(OUT)/seek_*.bin $(OUT)/sdrgap*.bin $(OUT)/ipprobe_*.bin $(OUT)/rtpoll_*.bin $(OUT)/mfm*.bin $(OUT)/ramtest_*.bin $(OUT)/vicerx_*.bin

.PHONY: all clean
