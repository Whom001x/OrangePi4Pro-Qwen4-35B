/* One 20 ms frame of 16 kHz signed mono PCM. No OS, FPU or libc required.
 * State is private to one utterance. Feed 320 samples at a time.
 * Returns 0 to keep listening, 1 when done, 2 after 7s without speech.
 * Only signal levels are considered. This is not a keyword recognizer.
 */
typedef struct {
    unsigned frames, voiced, silence;
} level_state;

int lamq_endpoint(level_state *s, const short *pcm) {
    unsigned level = 0;
    for (unsigned i = 0; i < 320; ++i) {
        int sample = pcm[i];
        level += (unsigned)(sample < 0 ? -sample : sample);
    }
    ++s->frames;
    if (level >= 320u * 210u) {
        ++s->voiced;
        s->silence = 0;
    } else {
        ++s->silence;
    }
    if (s->frames >= 350 && s->voiced < 8) return 2;
    return (s->voiced >= 8 && s->silence >= 55) || s->frames >= 1500;
}
