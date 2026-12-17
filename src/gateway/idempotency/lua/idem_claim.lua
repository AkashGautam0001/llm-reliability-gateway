-- Idempotency: claim a key for this request, or read who has it.
--
-- KEYS[1]  the key's record
-- ARGV[1]  this request's in-progress record
-- ARGV[2]  how long the claim lasts, in ms (the request's deadline plus a margin)
--
-- Returns nil if the key was free and is now claimed with ARGV[1]; otherwise the record
-- already there, unchanged: another request's claim, or a finished request's answer.
--
-- One script so the two steps can't be split: with SET NX then GET as separate calls,
-- the record could expire in between, leaving a request with neither a claim nor an
-- answer.

if redis.call('SET', KEYS[1], ARGV[1], 'NX', 'PX', ARGV[2]) then
  return nil
end
return redis.call('GET', KEYS[1])
