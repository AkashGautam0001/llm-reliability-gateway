-- Token bucket: add `delta` tokens (a refund), or take them (an overrun), atomically.
--
-- KEYS[1]  the bucket (a hash: tokens, ts), as token_bucket.lua keeps it
-- ARGV[1]  capacity
-- ARGV[2]  refill rate, in tokens per second
-- ARGV[3]  delta: positive gives tokens back, negative takes more
--
-- Returns the tokens now in the bucket, floored (negative while in debt).
--
-- Refills first, exactly as token_bucket.lua does, so the refund lands on today's level
-- and the cap applies after it: a refund never lifts a bucket past its capacity. A
-- negative delta may take the bucket below zero. That debt is real (the tokens were
-- used), and token_bucket.lua refuses everything until the refill has paid it off.

local capacity = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local delta = tonumber(ARGV[3])

local time = redis.call('TIME')
local now = tonumber(time[1]) * 1000000 + tonumber(time[2])  -- microseconds

local state = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(state[1])
local ts = tonumber(state[2])
if tokens == nil or ts == nil then
  tokens = capacity  -- expired while the call ran: it had refilled completely
  ts = now
end

local elapsed = math.max(0, now - ts)
tokens = math.min(capacity, tokens + elapsed * rate / 1000000 + delta)

local reset_ms = math.ceil((capacity - tokens) * 1000 / rate)
redis.call('HSET', KEYS[1], 'tokens', tokens, 'ts', now)
redis.call('PEXPIRE', KEYS[1], reset_ms + 1000)

return math.floor(tokens)
