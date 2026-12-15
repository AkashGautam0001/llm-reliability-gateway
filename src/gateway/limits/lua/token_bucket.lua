-- Token bucket: take `cost` tokens if the bucket holds that many, atomically.
--
-- KEYS[1]  the bucket (a hash: tokens, ts)
-- ARGV[1]  capacity: the most tokens the bucket holds (the burst)
-- ARGV[2]  refill rate, in tokens per second
-- ARGV[3]  cost: tokens this request takes
--
-- Returns {allowed (1|0), remaining (floored), retry_after_ms, reset_ms}:
-- retry_after_ms is how long until `cost` tokens are there (0 if allowed), reset_ms how
-- long until the bucket is full again.
--
-- Time comes from Redis (TIME), never from the caller: every gateway instance then
-- refills the same bucket on the same clock, whatever their own clocks say.

local capacity = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local cost = tonumber(ARGV[3])

local time = redis.call('TIME')
local now = tonumber(time[1]) * 1000000 + tonumber(time[2])  -- microseconds

local state = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(state[1])
local ts = tonumber(state[2])
if tokens == nil or ts == nil then
  tokens = capacity  -- a new (or expired) bucket starts full
  ts = now
end

-- Refill for the time since the last call. max(0, ...): never drain if TIME went back.
local elapsed = math.max(0, now - ts)
tokens = math.min(capacity, tokens + elapsed * rate / 1000000)

local allowed = 0
local retry_after_ms = 0
if tokens >= cost then
  tokens = tokens - cost
  allowed = 1
else
  retry_after_ms = math.ceil((cost - tokens) * 1000 / rate)
end

local reset_ms = math.ceil((capacity - tokens) * 1000 / rate)
redis.call('HSET', KEYS[1], 'tokens', tokens, 'ts', now)
-- Once full again the bucket is the same as no bucket: let Redis drop it then, so idle
-- keys cost no memory. The extra second keeps it from expiring a moment early.
redis.call('PEXPIRE', KEYS[1], reset_ms + 1000)

-- Tokens can be below zero after token_adjust.lua took an overrun: none remain then.
return {allowed, math.max(0, math.floor(tokens)), retry_after_ms, reset_ms}
