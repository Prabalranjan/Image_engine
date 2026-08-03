The one-sentence version
You draw a picture. A machine burns that picture out of a metal sheet with a laser. My program is the careful friend who checks your drawing before the machine starts — and tells you what's going to go wrong.

Why you need that friend
The laser is fast and dumb. It cuts exactly what you drew, even if what you drew is impossible. Metal is expensive, and machine time is expensive. So you want to find the problems on the screen, not after you've wasted a sheet of steel.

The problems it catches
The letter "O" problem. 🅾️ Draw an O and cut it out. The ring is fine — but the little circle in the middle? Nothing is holding it. It drops straight through the machine and is gone. Your O comes out looking like a plain circle. My program spots every one of these and says "this bit will fall out — connect it with a tiny bridge first." This is the single most valuable thing it does.

Bits that are too skinny. If part of your design is thinner than a strand of spaghetti, it gets hot, bends, and snaps when someone picks it up. The program measures the very thinnest part of your whole design and warns you.

Holes that are too small. The laser beam has a width — like a fat marker pen. You can't draw a dot smaller than the pen tip. Try to cut a hole tinier than the beam and you just get a burn mark, not a hole.

Lines that don't quite join up. If your shape has a gap in it, the piece never actually comes loose from the sheet. It just gets a scratch.

Lines drawn twice on top of each other. Really easy to do by accident when you copy-paste. The machine doesn't know — it cuts the same line twice, wasting time and burning the same spot again.

Wrong size. Some drawing files forget to say whether they're in millimetres or inches. That's how you accidentally cut something 25× too big. The program tells you loudly when a file didn't say.

What you get back
A little report card:

How big it is
How long the machine will take (about 1 minute 11 seconds for the example)
A list of everything wrong, and where on the drawing it is
What to do about each one
A score out of 100
A perfect design gets 100. The broken example one gets 68.

The honest limit
Right now it only looks and tells you. It doesn't fix anything — that's deliberate. It's like a spell-checker that underlines the mistakes but doesn't change your words yet.

Teaching it to fix things automatically is the next step, and I built it so that step slots straight in: every problem it finds already comes with the exact location and measurement a repair tool would need.