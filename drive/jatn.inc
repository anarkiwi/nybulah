; Drive code that the s4 monitor's J ran and that returns under ATN adds
; J_ATN to its return address, at the depth J left the stack: the J lands on
; the ATN release (burst.inc jatn) before its reply, and costs no cycle
; otherwise.
J_ATN    = 12
