# Evaluation results

Server: `https://mini-rag-pied.vercel.app` · document chunks: 2

| # | Question | Retrieval hit | Answer correct | Citation ok | Top rerank | Latency |
|---|---|---|---|---|---|---|
| 1 | How many items can a standard member borrow at once, and for how long are books loaned? | ✅ | ✅ | ✅ | 0.821 | 1178 ms |
| 2 | What is the late fee for a board game and is there a maximum? | ✅ | ✅ | ✅ | 0.738 | 1048 ms |
| 3 | When does the library open on Sundays? | ✅ | ✅ | ✅ | 0.607 | 1133 ms |
| 4 | Who is allowed to use the laser cutter? | ✅ | ✅ | ✅ | 0.492 | 1811 ms |
| 5 | How much does it cost a business to book a meeting room, and how far ahead can rooms be booked? | ✅ | ✅ | ✅ | 0.660 | 1829 ms |
| 6 | What is the library's annual budget? | n/a | ✅ | n/a | 0.231 | 729 ms |

- **Retrieval recall@top-n:** 100% (evidence passage reached the LLM)
- **Citation accuracy:** 100% (a cited passage contains the evidence)
- **Answer success rate:** 100% (6/6, incl. 1 out-of-scope question)
- **Average latency:** 1288 ms
