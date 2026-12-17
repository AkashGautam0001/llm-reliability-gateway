-- Idempotency: end this request's claim, with its answer or by giving the key back.
--
-- KEYS[1]  the key's record
-- ARGV[1]  the in-progress record this request claimed the key with
-- ARGV[2]  the finished record to store; empty to delete the claim instead
-- ARGV[3]  how long the finished record is kept, in ms
--
-- Returns 1 if the claim was still this request's and has been replaced, 0 if not.
--
-- Compare-and-swap: a request whose claim expired (it ran past its deadline) and was
-- taken by a retry must not overwrite or delete that retry's record.

if redis.call('GET', KEYS[1]) ~= ARGV[1] then
  return 0
end
if ARGV[2] == '' then
  redis.call('DEL', KEYS[1])
else
  redis.call('SET', KEYS[1], ARGV[2], 'PX', ARGV[3])
end
return 1
