
## Terms cheat sheet

![One bar: beats, grid slots and notes](docs/bar_explainer.png)

The picture shows one bar in 4/4. Read it top to bottom: beats, then the finer grid slots, then notes
sitting on the grid. Each note is just "where it starts" and "how long it lasts".

**Music terms**

**Note.** One sound with a pitch (how high or low) that starts at some moment and lasts for some time.
In the picture, each coloured box is one note.

**Pitch.** How high or low a note is. We store it as a MIDI number: 60 is middle C, 61 is the next key up
(C#), 62 is D, and so on. 72 is the C one octave higher.

**Semitone.** The smallest step between two notes, one piano key to the next (white or black).

**Octave.** 12 semitones. The note name repeats, just higher: C60 and C72 are both "C".

**Beat.** One foot tap. The steady pulse you tap along to.

**Bar (measure).** A group of beats. Music is cut into bars like a text is cut into lines.

**Time signature (4/4).** How the beats are counted. The top number is how many beats are in a bar, so
4/4 means "1, 2, 3, 4" per bar. The bottom number only says what kind of note one beat is, and we ignore
it. A waltz is 3/4: three taps per bar. This is not the key.

**Key (C major, A minor).** Which notes sound "at home" in the piece. C major is mostly the white piano
keys. The key says nothing about counting.

**Mode.** Major (usually bright) or minor (usually darker). A key is a note plus a mode.

**Part.** One instrument or voice line (violin, bass, right hand of the piano). Several parts playing
together make a multi-part score.

**Chord.** Several notes sounding at the same time.

**Harmony.** What the parts sound like together, the chords they form.

**Rest.** A moment of silence. We do not store rests: silence is just a gap between notes.

**Tie.** Two notes of the same pitch joined into one longer note.

**Tuplet.** Notes squeezed into an uneven split, such as 3 notes in the time of 2. They do not fit our
grid, so we drop pieces that have them.

**Quantization.** Snapping a note's start and length to the nearest grid slot. Real performances are a bit
off the grid, so this tidies them up.

**Score.** The written music (notes on paper). MusicXML is a file format for scores. MIDI is a file
format for performances (what was played and when), with no real notation.

**Our grid terms**

**Grid slot.** One tiny step of time. We cut each beat into 4 slots, so a 4/4 bar has 16 slots (0 to 15).

**pos.** The slot where a note starts, inside its bar (0 to 15).

**dur.** How many slots the note lasts. 4 slots is one beat, 16 slots is the whole bar.

**bar.** Which bar the note starts in (0 is the first bar).

**One note as numbers.** (part, bar, pos, pitch, dur). Example: (0, 2, 4, 62, 4) means part 0, third bar,
starts on slot 4 (beat 2), pitch D, lasts one beat.