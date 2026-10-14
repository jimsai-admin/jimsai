"""MLM - JimsAI core: one brain behind tell / ask / forget / do.

    from mlm.brain import Brain
    brain = Brain("me")                 # one person's brain (their memories + personal rows)
    brain.handle("my sister tolu is a nurse")   -> Reply(kind="tell", ...)
    brain.handle("what does tolu do")           -> Reply(kind="ask", text="nurse", ...)
    brain.forget(memory_id)             # removes the memory AND exactly undoes what was learned from it
"""
