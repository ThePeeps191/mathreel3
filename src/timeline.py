"""Stereo Hearts (Gym Class Heroes ft. Adam Levine): the bridge and the first half of the last chorus, as a reel clock.

Bar downbeats sit on 181.095 + 2.66667*k seconds of the official audio (checked against drum attacks).
The reel clock t is song time minus S0."""
BPM = 90.0
BEAT = 60.0 / BPM                 # 0.66667 s
BAR = 4 * BEAT
D0 = 181.095                      # the chorus drop, "My heart's a stereo"
S0 = D0 - 8 * BAR - 0.50          # reel t = 0: half a second before "I only pray"


def bar(j):
    """Reel time of the downbeat of bar j (bar 0 = "I only pray ...", bar 8 = the chorus drop)."""
    return 0.50 + j * BAR


T_KICK = bar(4)                   # kick, bass and claps return: "I'll take your hand and hold it closer to mine"
T_RISE = bar(7)                   # riser and snare roll
T_DROP = bar(8)                   # "My heart's a stereo"
T_NOTE = bar(10) + 2 * BEAT       # "... in every note"
T_OH = [bar(11), bar(11) + 0.5 * BEAT, bar(11) + 2 * BEAT, bar(11) + 2.5 * BEAT]   # "oh, oh" then "(oh, oh)": short, long
T_TOP = T_OH[3]                   # the top of the climb, on the last "(oh)"
T_RADIO = bar(12)                 # crash, "Make me your radio": the last hit of the reel
DUR = T_RADIO + 5.0               # the crash rings out under the last picture
T_START = 0.13                    # the reel begins here, a breath before the first sung word
RATE = 1.05                       # the finished reel plays this much faster than the recording (1.0 = as recorded)
