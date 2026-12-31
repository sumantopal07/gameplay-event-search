# What turned out differently from the design

Real footage and testing changed these points. Everything else follows the design document.

| Design | Now | Why |
|---|---|---|
| "Mission passed" is read from a banner | It cannot be found yet, and the program says so | GTA 6 shows no words for it, only a guitar riff |
| The wanted level is over when the stars disappear | It is over when they turn red | Red means the police lost you but still know you. It can stay for a long time |
| | A hollow star also counts as "crime reported" | It appears together with the note, and is easier to see |
| YAMNet names the sounds | CED does | Same list of sound names, newer and smaller, and it runs in the same library as Whisper |
| Long recordings are cut into files | They are read as time ranges | Exact times, and no second copy of a 20 GB file |
| A clip gets 5 seconds on each side | Each event has its own lead-in, for example 8 s before a crash and 3 s after | The lead-up is the interesting part of a crash |
| Text recognition runs when the picture changes | Banners are only looked for on a black, red or blue screen | They never come on a normal picture. This halved the time |
| A language model splits the sentence | Rules do. The model gets only sentences in which the rules find nothing | Same answer every time, at once and for free |
| Qwen3-Embedding matches descriptions | A 16 MB model does, and Qwen3-Embedding is a setting (`EMBED_MODEL`) | Works without Ollama |
| Every result is checked by the video model | Only what the screen does not already prove | A Busted banner needs no second opinion |
| | "Right" and "wrong" buttons, results first and checks after | Ideas from Google Photos |
| Loud spikes and sudden jumps in the picture choose the clips to look at | Deep thuds, bangs, the game's own notes and police chases do | Sirens and music hide a crash, but not its thud. No real crash came with a jump in the picture |
| Scenes are described last | First, and the description also points at moments worth a closer look | It sees things that make no sound |
| Recordings in HDR are not supported | They are converted | The PS5 records in HDR by default |
| A local model gets 16 pictures | It gets 4 sheets with 4 pictures each | Every image costs it about 1,000 tokens, however small it is |
| The project ends with the clip | It also writes a YouTube post and uploads it after a yes | Asked for on 31 December |
| A red star means the police lost you | A red outline means it too | Seen for three and a half minutes in an own recording. It was first taken for a newly reported crime |
| | No "escaped the police" when only the outline was lit | The police never knew who it was, so nobody was after you |
