//! The story: who is in the world, what they say, and what it changes. Everything here ends up as
//! constant weights: a line of dialogue is one channel, and moving to the next line is a matrix.

macro_rules! names { ($count:ident: $($n:ident)*) => { names!(@ 0usize; $($n)*); pub const $count: usize = [$(stringify!($n)),*].len(); }; (@ $i:expr; $n:ident $($r:ident)*) => { pub const $n: usize = $i; names!(@ $i + 1; $($r)*); }; (@ $i:expr;) => {}; }

// Things that can have happened.
names!(FLAGS: INTRO BIAS_MET SIGGY_MET PLUS PLUS_KEPT OPEN SURGE REMEMBER MINA_MET CLIMB MAX_BEATEN SUMMED BEATEN ADDED CUT ENDED
    N2_GONE N3_GONE N4_GONE N5_GONE A1_GONE A2_GONE A3_GONE OVER_GONE P1_GOT P2_GOT P3_GOT P4_GOT P5_GOT P6_GOT);
// Who and what stands in the world, in the order of `ENTITIES`.
names!(ACTORS: BIAS SIGGY RELU DROPOUT ADAM MINA MAX PRUNER N1 N2 N3 N4 N5 A1 A2 A3 OVER P1 P2 P3 P4 P5 P6 SIGN1 SIGN2 SIGN3 GRAVE1 GRAVE2);

/// What they look like; the shapes are in `world.rs`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind { Pine, PineTall, Maple, Poplar, Rock, Crystal, HouseRed, HouseBlue, Lamp, Stump, DeadTree, Blossom, Pillar, Mushroom, Sign, Grave, Bias, Siggy, Relu, Dropout, Adam, Mina, Max, Pruner, Noise, Nan, Overfit, Patch }
pub const KINDS: usize = Kind::Patch as usize + 1;
use Kind::*;

/// Row of the world (4 units each), x relative to the middle of the land, and what makes it move or go.
pub struct Entity { pub kind: Kind, pub row: usize, pub x: f32, pub size: f32, pub gone: Option<usize>, pub aside: Option<(usize, f32)>, pub foe: Option<Foe> }
/// Beating it sets the flag and starts the scene.
#[derive(Clone, Copy)]
pub struct Foe { pub name: &'static str, pub life: f32, pub hit: f32, pub xp: f32, pub flag: usize, pub after: &'static str }

pub fn entities() -> Vec<Entity> {
    let e = |kind, row, x| Entity { kind, row, x, size: 1.0, gone: None, aside: None, foe: None };
    let foe = |kind, row, x, name, life, hit, xp, flag, after| Entity { gone: Some(flag), foe: Some(Foe { name, life, hit, xp, flag, after }), ..e(kind, row, x) };
    let patch = |row, x, flag| Entity { gone: Some(flag), ..e(Patch, row, x) };
    vec![
        e(Bias, 6, 2.6), Entity { size: 0.8, ..e(Siggy, 9, -3.4) }, Entity { aside: Some((OPEN, 3.4)), ..e(Relu, 14, 0.0) },
        e(Dropout, 21, -4.4), e(Adam, 25, 3.8), e(Mina, 34, -2.8),
        Entity { gone: None, aside: Some((MAX_BEATEN, 3.6)), ..foe(Max, 43, 0.0, "MAX", 64.0, 10.0, 26.0, MAX_BEATEN, "max won") },
        Entity { gone: Some(CUT), size: 1.35, ..foe(Pruner, 57, 0.5, "THE PRUNER", 130.0, 14.0, 0.0, BEATEN, "pruner won") },
        foe(Noise, 11, 3.0, "NOISE", 11.0, 3.0, 8.0, PLUS, "first won"),
        foe(Noise, 18, 0.4, "NOISE", 15.0, 4.0, 8.0, N2_GONE, "noise won"),
        foe(Noise, 23, 2.4, "NOISE", 20.0, 7.0, 9.0, N3_GONE, "noise won"),
        foe(Noise, 38, 1.8, "NOISE", 32.0, 9.0, 11.0, N4_GONE, "noise won"),
        foe(Noise, 48, 1.2, "NOISE", 44.0, 13.0, 15.0, N5_GONE, "noise won"),
        foe(Nan, 27, -1.8, "NaN", 24.0, 7.0, 12.0, A1_GONE, "nan won"),
        foe(Nan, 40, -1.6, "NaN", 34.0, 10.0, 14.0, A2_GONE, "nan won"),
        foe(Nan, 51, -1.4, "NaN", 46.0, 13.0, 18.0, A3_GONE, "nan won"),
        foe(Overfit, 29, 0.0, "OVERFIT", 44.0, 9.0, 16.0, OVER_GONE, "over won"),
        patch(8, 5.2, P1_GOT), patch(19, 5.0, P2_GOT), patch(26, -5.2, P3_GOT), patch(36, 5.4, P4_GOT), patch(41, 4.8, P5_GOT), patch(53, 4.6, P6_GOT),
        e(Sign, 12, -2.4), e(Sign, 31, 2.6), e(Sign, 46, -2.4), e(Grave, 49, -4.2), e(Grave, 54, -3.6),
    ]
}

/// Stands for the line in which the player picks an ending.
pub const CHOICE: &str = "?";
pub enum Then { End, Fight, Respawn, Choose(&'static str, &'static str) }
use Then::*;
/// A run of lines. `who` starts it when Eps is near: on a key press, or by itself if `touch`.
pub struct Scene { pub name: &'static str, pub who: Option<usize>, pub touch: bool, pub yes: &'static [usize], pub no: &'static [usize], pub lines: Vec<(&'static str, &'static str)>, pub set: &'static [usize], pub then: Then }

pub fn scenes() -> Vec<Scene> {
    let talk = |who, yes, no, set, lines| Scene { name: "", who: Some(who), touch: false, yes, no, lines, set, then: End };
    let touch = |who, yes, no, lines, then| Scene { name: "", who: Some(who), touch: true, yes, no, lines, set: &[], then };
    let cut = |name, set, then, lines| Scene { name, who: None, touch: false, yes: &[], no: &[], lines, set, then };
    let mut s = vec![
        cut("intro", &[INTRO], End, vec![
            ("", "Deep inside a machine there is a country made of numbers. Its people are called weights."),
            ("", "Some weights are great. Some are small. The smallest of them all is worth 0.0001. Its name is Epsilon."),
            ("EPS", "...Did the sky just flicker?"),
            ("EPS", "Granny Bias will know. She lives just up the path."),
        ]),
        // ---- Input Village ----
        talk(BIAS, &[], &[BIAS_MET], &[BIAS_MET], vec![
            ("GRANNY BIAS", "Good evening, Eps! Or morning. I am always off by a little, dear."),
            ("EPS", "Granny, the sky flickered. And the lamps by the shore are out."),
            ("GRANNY BIAS", "So it has begun. The Pruner is awake in the Last Layer. He cuts every weight that is too small to matter."),
            ("EPS", "How small is too small?"),
            ("GRANNY BIAS", "...Smaller than 0.01, dear."),
            ("EPS", "Oh. I'm 0.0001."),
            ("GRANNY BIAS", "Then you had better talk to him before he talks to you. Go north, over the bridge. Relu guards it."),
            ("GRANNY BIAS", "He only lets positive things pass. Cheer up a bit first! And little Siggy is upset. Do look in on her."),
        ]),
        talk(BIAS, &[BIAS_MET], &[OPEN], &[], vec![("GRANNY BIAS", "The bridge is north, dear. Relu lets nothing negative through. Have you seen Siggy? She is by the path, sulking.")]),
        talk(BIAS, &[OPEN], &[ENDED], &[], vec![("GRANNY BIAS", "Nobody has ever measured me right either, Eps. It never stopped me from being added.")]),
        talk(BIAS, &[ENDED], &[], &[], vec![("GRANNY BIAS", "I knew you would manage. I was off by about a day.")]),
        talk(SIGGY, &[], &[SIGGY_MET, PLUS], &[SIGGY_MET], vec![
            ("SIGGY", "Go away. I'm 0.98 sure I'm going to cry."),
            ("EPS", "What happened, Siggy?"),
            ("SIGGY", "I had a plus sign. A shiny one! A Noise came out of the static and took it. It's right up the path."),
            ("EPS", "I'll get it back. How hard can it be to fight a Noise?"),
            ("SIGGY", "For you? I'm 0.03 sure you'll win. That's more than zero!"),
        ]),
        talk(SIGGY, &[SIGGY_MET], &[PLUS], &[], vec![("SIGGY", "The Noise is up the path. If you hit SPACE just as you land, it hurts more. I'm 0.99 sure.")]),
        talk(SIGGY, &[PLUS], &[PLUS_KEPT], &[PLUS_KEPT], vec![
            ("SIGGY", "My plus sign! You did it! You really did it!"),
            ("SIGGY", "You know what? You keep it. You're about to go somewhere awful, and I'm already positive."),
            ("", "You got the PLUS SIGN. It is warm, and it hums a little."),
        ]),
        talk(SIGGY, &[PLUS_KEPT], &[ENDED], &[], vec![("SIGGY", "I'm 0.9999 sure you'll come back. That last bit missing? That's you. That's exactly how big you are.")]),
        talk(SIGGY, &[ENDED], &[], &[], vec![("SIGGY", "One. I'm one whole sure. I didn't know I could do that!")]),
        touch(N1, &[], &[PLUS], vec![("NOISE", "kssshhh... mine... kssh... shiny..."), ("", "The Noise is holding something that glows. Pick a move with LEFT and RIGHT, and press SPACE.")], Fight),
        cut("first won", &[], End, vec![("", "The Noise fades into silence. It leaves Siggy's plus sign behind."), ("EPS", "I won? I won! I should bring this back to Siggy.")]),
        talk(RELU, &[], &[PLUS_KEPT, OPEN], &[], vec![
            ("RELU", "HALT. I am Relu. What is negative stops here. What is positive walks on."),
            ("EPS", "I'm neither, really. I'm nearly nothing."),
            ("RELU", "Nearly nothing is not nothing. But you look glum. Bring me one positive thing, and you may pass."),
        ]),
        talk(RELU, &[PLUS_KEPT], &[OPEN], &[OPEN], vec![
            ("RELU", "HALT. What is that you are carrying?"),
            ("EPS", "It's a plus sign. A friend gave it to me."),
            ("RELU", "...It is the most positive thing I have ever seen."),
            ("RELU", "Pass, small one. And hear this: I have stood here all my life, and I never let a zero through. You, I let through."),
        ]),
        talk(RELU, &[OPEN], &[ENDED], &[], vec![("RELU", "I would come along. But if I leave, who will say no?")]),
        talk(RELU, &[ENDED], &[], &[], vec![("RELU", "I said YES today. Twice. It was not unpleasant.")]),
        talk(SIGN1, &[], &[], &[], vec![("SIGN", "NORTH: the Hidden Woods. Nobody outside knows what happens in there. That is why it is called hidden.")]),
        // ---- Hidden Woods ----
        talk(DROPOUT, &[], &[REMEMBER], &[REMEMBER], vec![
            ("DROPOUT", "Oh! You can see me? Half the time I'm not even here."),
            ("DROPOUT", "They switch me off at random, you know. So the others learn to do without me. They learned it very well."),
            ("EPS", "Doesn't anyone remember you?"),
            ("DROPOUT", "They remember how to manage without me. It's not the same."),
            ("EPS", "Then I'll remember you. Dropout. See? It's easy."),
            ("DROPOUT", "...Say it once more when it gets dark, will you? I might just turn up."),
        ]),
        talk(DROPOUT, &[REMEMBER], &[], &[], vec![("DROPOUT", "Still here! Well, on and off.")]),
        talk(ADAM, &[], &[SURGE], &[SURGE], vec![
            ("ADAM", "Mind the slope, child. I've been walking downhill all my life. It's my job. I'm an optimizer."),
            ("EPS", "I need to get to the Pruner. But I'm too weak."),
            ("ADAM", "Weak? No. You just take one step at a time and forget the last one. Don't! Carry it with you. That's momentum."),
            ("", "Eps learned SURGE! It costs 3 spark. Guarding and well-timed hits bring spark back."),
            ("ADAM", "One warning. The thing at the end of these woods learns your moves by heart. Never do the same thing twice."),
        ]),
        talk(ADAM, &[SURGE], &[ENDED], &[], vec![("ADAM", "Small steps, child. Everyone who ever got anywhere got there in small steps. I've checked.")]),
        talk(ADAM, &[ENDED], &[], &[], vec![("ADAM", "I may have found the bottom at last. It has a rather nice view upwards.")]),
        touch(OVER, &[], &[OVER_GONE], vec![("OVERFIT", "I know you. You have one antenna. You have two legs. You will do what you did before."), ("OVERFIT", "I have seen EVERYTHING. I have learned EVERYTHING. There is NOTHING NEW.")], Fight),
        cut("over won", &[], End, vec![("OVERFIT", "But... that was not... in the examples..."), ("EPS", "That's what new means.")]),
        // ---- Valley of the Local Minimum ----
        talk(SIGN2, &[], &[], &[], vec![("SIGN", "Welcome to LOCAL MINIMUM. Lowest place around! Why go on? Every way out is uphill.")]),
        talk(MINA, &[], &[MINA_MET], &[MINA_MET], vec![
            ("MINA", "Mmm. A visitor. Sit. Everyone who comes here stays. It's the best place there is."),
            ("EPS", "How do you know it's the best?"),
            ("MINA", "I took one step that way. Worse. One step the other way. Worse. So this is the best. That's science."),
            ("EPS", "Did you ever take a hundred steps?"),
            ("MINA", "...What an awful thing to ask somebody on such a nice evening."),
        ]),
        talk(MINA, &[MINA_MET], &[CLIMB, ENDED], &[CLIMB], vec![
            ("MINA", "I keep thinking about your hundred steps. It's ruined my whole nap."),
            ("MINA", "If you get out, shout. I'd like to know which way you went."),
        ]),
        talk(MINA, &[CLIMB], &[ENDED], &[], vec![("MINA", "Forty-one. Forty-two. I'm practising. On the spot, for now.")]),
        talk(MINA, &[ENDED], &[], &[], vec![("MINA", "I did it. A hundred steps! It was worse for ninety-nine of them. And then, oh, Eps. You should see it.")]),
        touch(MAX, &[], &[MAX_BEATEN], vec![
            ("MAX", "Stop there, crumb. I am MAX. Out of every group, one goes on: the biggest. That is me. That is always me."),
            ("EPS", "Then why are you still down here in the valley?"),
            ("MAX", "..."),
            ("MAX", "I will enjoy rounding you down."),
        ], Fight),
        cut("max won", &[], End, vec![
            ("MAX", "I lost? To THAT? You're not even a whole number!"),
            ("EPS", "Why are you really still here, Max?"),
            ("MAX", "...Because the Pruner scares me. If only the biggest goes on, then one day somebody is bigger. And then I'm nothing."),
            ("EPS", "I've been nearly nothing all my life. It's not so bad. You meet nice people."),
            ("MAX", "Hmf. Go, then. Before I say something kind."),
        ]),
        talk(MAX, &[MAX_BEATEN], &[ENDED], &[], vec![("MAX", "If you need somebody big, shout. I'm not saying I'd come. I'm saying shout.")]),
        talk(MAX, &[ENDED], &[], &[], vec![("MAX", "I've counted again. The biggest thing in this whole net is all of us. I checked twice. I hate it. I love it.")]),
        // ---- The Last Layer ----
        talk(SIGN3, &[], &[ADDED], &[], vec![("SIGN", "THE LAST LAYER. Quiet please. (Somebody has cut the bottom half off this sign.)")]),
        talk(SIGN3, &[ADDED], &[], &[], vec![("SIGN", "THE LAST LAYER. Mind the seedlings.")]),
        talk(GRAVE1, &[], &[], &[], vec![("STONE", "WEIGHT 7. 0.004. \"It hardly did anything.\""), ("EPS", "...It lit the lamps on the shore. Every evening.")]),
        talk(GRAVE2, &[], &[], &[], vec![("STONE", "WEIGHT 0. 0.000. \"The first.\""), ("EPS", "The first one cut. There are fresh flowers here. Who brings flowers to a place like this?")]),
        touch(PRUNER, &[], &[BEATEN], vec![
            ("THE PRUNER", "0.0001. I heard you coming. You are very quiet, but it is quieter here."),
            ("EPS", "You have to stop. The lamps are going out. People are afraid."),
            ("THE PRUNER", "People are noise. I take away what does not matter, and what is left is clean, and fast, and still."),
            ("THE PRUNER", "Hold still. You won't be missed. I have done the sums."),
        ], Fight),
        cut("sum", &[SUMMED], Fight, vec![
            ("THE PRUNER", "You see? Everything you do rounds to zero. It is not cruel. It is arithmetic."),
            ("EPS", "It's dark. I can't... Dropout? Are you there? Anybody?"),
            ("DROPOUT", "You said my name! I'm here. I'm really, really here. Plus one."),
            ("RELU", "HALT. I left the bridge. The answer is YES. Plus one."),
            ("SIGGY", "I'm 1.0 sure about you! Plus one!"),
            ("GRANNY BIAS", "And me, dear. I'm always a little extra. Plus one."),
            ("MAX", "You shouted. I came. Tell NOBODY. Plus... a lot."),
            ("EPS", "Did you put that in your sums, Pruner? Alone I round to zero. But nobody here is alone!"),
            ("", "Everyone's value flows into Eps. Your hits count now!"),
        ]),
        cut("pruner won", &[], Choose("cut", "add"), vec![
            ("THE PRUNER", "Enough... Enough. The sum is... not zero."),
            ("EPS", "The stone back there. Weight 0. The first one cut. That was you."),
            ("THE PRUNER", "They said I did not matter. So I made a world where nothing small could be hurt again. Because nothing small was left."),
            ("THE PRUNER", "Do it, then. I am worth nothing. Round me down."),
            ("EPS", CHOICE),
        ]),
        cut("cut", &[CUT], Choose("quiet", "quiet"), vec![
            ("", "One cut. It makes no sound at all."),
        ]),
        cut("quiet", &[ENDED], End, vec![
            ("", "The net is safe, and fast, and a little smaller. The lamps come back on. Nobody asks about the one who is missing."),
            ("", "In the Last Layer something still needs tidying up. The scissors fit your hand rather well."),
            ("", "THE END... of one way to do the sum. Thank you for playing EPSILON."),
        ]),
        cut("add", &[ADDED], Choose("dawn", "dawn"), vec![
            ("EPS", "Zero plus nearly nothing. Do you know what that makes?"),
            ("THE PRUNER", "...Nearly nothing."),
            ("EPS", "Nearly nothing is not nothing. A guard taught me that. Come on. The stumps need water."),
        ]),
        cut("dawn", &[ENDED], End, vec![
            ("", "And in the Last Layer, for the first time in a very long time, something grows."),
            ("", "Every picture you have just seen was a sum of very small weights. Leave one out, and it is a different picture."),
            ("", "THE END. Thank you for playing EPSILON. And for not rounding down."),
        ]),
        talk(PRUNER, &[ADDED], &[], &[], vec![("THE PRUNER", "This one is a cherry. It has grown 0.0001 since this morning. I measured. I measure it every morning.")]),
        // ---- Anywhere ----
        cut("noise won", &[], End, vec![("", "The Noise fades into silence.")]),
        cut("nan won", &[], End, vec![("", "The NaN looks at itself, finds that it is not equal to itself, and leaves.")]),
        cut("lost", &[], Respawn, vec![("", "Everything grows very quiet..."), ("GRANNY BIAS", "Not yet, dear. You are still in the sum. Up you get.")]),
    ];
    for (who, flag, line) in [(N2, N2_GONE, "ksshh... this is... our... kssh... forest..."), (N3, N3_GONE, "kssshHHHH!"), (N4, N4_GONE, "kssh... stay... stay... kssh..."), (N5, N5_GONE, "KSSSHHHHH... nothing... matters... kssh...")] { s.push(touch(who, &[], [&[N2_GONE], &[N3_GONE], &[N4_GONE], &[N5_GONE]][flag - N2_GONE], vec![("NOISE", line)], Fight)) }
    for (who, flag, line) in [(A1, A1_GONE, "I am a number! I am NOT a number! I am"), (A2, A2_GONE, "Zero over zero! Zero over zero! Guess how hard I hit!"), (A3, A3_GONE, "Everything I touch becomes me.")] { s.push(touch(who, &[], [&[A1_GONE], &[A2_GONE], &[A3_GONE]][flag - A1_GONE], vec![("NaN", line)], Fight)) }
    for i in 0..6 {
        const GOT: [&[usize]; 6] = [&[P1_GOT], &[P2_GOT], &[P3_GOT], &[P4_GOT], &[P5_GOT], &[P6_GOT]];
        s.push(Scene { set: GOT[i], ..touch(P1 + i, &[], GOT[i], vec![("", "You found a PATCH! Use it in a fight to mend 30 life.")], End) });
    }
    s
}

/// What to do next: shown while flag `.0` is set and `.1` is not.
pub const GOALS: [(usize, usize, &str); 9] = [
    (INTRO, BIAS_MET, "Find Granny Bias"), (BIAS_MET, PLUS, "Win back Siggy's plus sign"), (PLUS, PLUS_KEPT, "Bring Siggy her plus sign"), (PLUS_KEPT, OPEN, "Show Relu something positive"),
    (OPEN, OVER_GONE, "Cross the Hidden Woods"), (OVER_GONE, MAX_BEATEN, "Climb out of the valley"), (MAX_BEATEN, BEATEN, "Find the Pruner"),
    (ADDED, FLAGS, "Visit your friends"), (CUT, FLAGS, "It is quiet now"),
];
pub const REGIONS: [(usize, &str, &str); 4] = [(0, "INPUT VILLAGE", "where everything begins"), (15, "THE HIDDEN WOODS", "what happens here stays here"), (30, "LOCAL MINIMUM", "a valley with no way down"), (45, "THE LAST LAYER", "quiet, please")];
pub const MOVES: [(&str, &str, &str); 4] = [
    ("STRIKE", "Hit it. Press SPACE when the ! shows to hit harder.", "Eps strikes!"),
    ("GUARD", "Take a quarter of the harm, and gain 2 spark.", "Eps stands firm."),
    ("SURGE", "Hits twice as hard. Costs 3 spark.", "Eps lets the last step carry the next. SURGE!"),
    ("PATCH", "Mend 30 life.", "Eps puts on a patch."),
];
