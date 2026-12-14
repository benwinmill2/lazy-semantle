# lazy-semantle

> Imagine a world full of fun daily games to occupy yourself with. But you're better than that. You dont want to have to think for a little bit every day, you just want to think one time really hard and then have that carry over to every iteration of the game for the rest of your life.

Well I did that and my beautiful brain with the help of claude (thanks claude) has given birth to this semantle solver.

The thought process that went into this was as follows: 

* Semantle encodes the meaning of each word using googles Word2Vec, a very simple neural network.
* My original thought was that LLM's might have some ability to try and triangulate (or 301-angulating??) the word based on some very small amount of guesses. 

Well I was right but not exactly. The program in this repo is the result of this 15 minute gander into the world of Word2Vec.
