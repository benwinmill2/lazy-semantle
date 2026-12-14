# lazy-semantle
Solves [Semantle](https://semantle.com) in about 3 guesses. You type in each score the game shows you, and it tells you the next word to guess.

> Imagine a world full of fun daily games to occupy yourself with. But you're better than that. You dont want to have to think for a little bit every day, you just want to think one time really hard and then have that carry over to every game for the rest of your life.

I was in your place too, and so my beautiful brain with the help of claude (thanks claude) has given birth to this semantle solver.

The thought process that went into this was as follows: 

* Semantle encodes the meaning of each word using Google's Word2Vec, a very simple neural network.
* My original thought was that LLM's might have some ability to try and triangulate (or 301-angulating??) the word based on some very small amount of guesses. 

Well I was right but not exactly. An LLM can't do the triangulating by feel, but a short program holding the real vectors can. The program in this repo is the result of this 15 minute gander into the world of Word2Vec.



# How to use ts: 

You need Python 3. Put `semantle.py` and `semantle_data.npz` in the same folder, then open a terminal in that folder and run:

```
python3 -m venv venv
source venv/bin/activate
pip install numpy
```

On Windows, activate with `venv\Scripts\activate` instead of `source venv/bin/activate` but im on mac

Each time you open a new terminal window, run `source venv/bin/activate` again before playing

I'm set up, now what? 

1. Open Semantle and guess charmed
2. Note the score the game shows, for example 7.31, and run:

   ```
   python semantle.py play charmed:7.31
   ```

3. The program prints the next word to guess. Enter it in the game, then rerun the command with every guess and score so far:

   ```
   python semantle.py play charmed:7.31 direct:5.74
   ```

4. Repeat until it says `candidates left: 1`. That word is the answer.

5. go brag to your friends about your new talent.
