"""
Vision-Language Model from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - split_image_into_patches
import torch

def split_image_into_patches(image, patch_size):
    """Split an image tensor (B, C, H, W) into a sequence of (patch_size, patch_size) patches.

    Returns a tensor of shape (B, num_patches, C, patch_size, patch_size) in row-major order.
    """
    # TODO: split the (B, C, H, W) image into (B, num_patches, C, patch_size, patch_size).
    B, C, H, W = image.shape
    # crop the images to (B, C, patch_row, patch_col, patch_size, patch_size), first height, then width
    patches = image.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
    # reshape the patches so that is can read RGB from left to right
    patches = patches.permute(0, 2, 3, 1, 4, 5)
    N = (H // patch_size) * (W // patch_size)
    return torch.reshape(patches, (B, N, C, patch_size, patch_size))
    pass

# Step 2 - flatten_patches
def flatten_patches(patches):
    # TODO: flatten each patch's channel and spatial dims into one vector, keep (B, N) leading dims.
    B, num_patches, C, patch_size1, patch_size2 = patches.shape
    return patches.reshape(B, num_patches, C * patch_size1 * patch_size2)
    pass

# Step 3 - linear_projection
import torch

def linear_projection(x, weight, bias):
    """Apply y = x @ weight.T + bias with arbitrary leading dims on x."""
    # TODO: compute the affine map y = x @ weight.T + bias
    return x @ weight.T + bias
    pass

# Step 4 - project_patches_to_embeddings
import torch

def project_patches_to_embeddings(flat_patches, patch_proj_weight, patch_proj_bias):
    # TODO: Linearly project flattened image patches into the ViT embedding dimension.
    y = linear_projection(flat_patches, patch_proj_weight, patch_proj_bias)
    return y
    pass

# Step 5 - prepend_class_token
import torch

def prepend_class_token(patch_embeddings, class_token):
    """Prepend a learnable [CLS] token to the patch embedding sequence.

    patch_embeddings: (B, num_patches, embed_dim)
    class_token:      (1, 1, embed_dim)
    returns:          (B, num_patches+1, embed_dim)
    """
    # TODO: prepend the [CLS] token to every sequence in the batch
    B, N, D = patch_embeddings.shape
    tok_expand = class_token.expand(B, 1, D)
    patch = torch.cat((tok_expand, patch_embeddings), 1)
    return patch
    pass

# Step 6 - add_position_embeddings
import torch

def add_position_embeddings(tokens, position_embeddings):
    """Add learnable position embeddings to a (B, S, D) token sequence."""
    # TODO: combine tokens (B, S, D) with position_embeddings (1, S, D) via broadcasting.
    return tokens + position_embeddings
    pass

# Step 7 - compute_attention_scores
import torch

def compute_attention_scores(q, k):
    """Compute raw attention scores Q @ K^T.

    q: (..., Sq, d_head)
    k: (..., Sk, d_head)
    returns: (..., Sq, Sk)
    """
    # TODO: compute the raw attention scores as Q times K-transpose
    return torch.matmul(q, torch.transpose(k, -2, -1))
    pass

# Step 8 - scale_attention_scores
import torch
import math

def scale_attention_scores(scores, d_head):
    """Scale raw attention scores so softmax inputs stay well-conditioned."""
    # TODO: Divide raw attention scores by a constant derived from d_head.
    return scores / math.sqrt(d_head)
    pass

# Step 9 - apply_attention_mask
def apply_attention_mask(scores, mask):
    # TODO: add an additive mask (0 = allowed, -inf = blocked) to attention scores.
    if mask is None:
        scores = scores
    else:
        scores = scores + mask
    return scores
    pass

# Step 10 - attention_softmax
import torch

def attention_softmax(masked_scores):
    """Softmax over the last (key) axis of attention scores."""
    # TODO: convert masked attention scores into normalized weights over the key axis
    return torch.softmax(masked_scores, dim = -1)
    pass

# Step 11 - attention_context
import torch

def attention_context(attn_weights, v):
    """Combine attention weights with values to produce context vectors."""
    # TODO: return a tensor of shape (..., Sq, d_head) from attn_weights and v
    return attn_weights @ v
    pass

# Step 12 - scaled_dot_product_attention
import torch

def scaled_dot_product_attention(q, k, v, mask=None):
    """Compose score, scale, mask, softmax, and context into full attention."""
    # TODO: compose the five attention primitives into a single forward pass.
    d_head = q.shape[-1]
    scores = compute_attention_scores(q, k)
    scaled_scores = scale_attention_scores(scores, d_head)
    masked_scores = apply_attention_mask(scaled_scores, mask)
    probs = attention_softmax(masked_scores)
    values = attention_context(probs, v)
    return values
    pass

# Step 13 - split_into_heads
import torch

def split_into_heads(x, num_heads):
    """Reshape (B, S, d_model) into (B, num_heads, S, d_head)."""
    # TODO: split the last dim into (num_heads, d_head) and move heads next to batch
    B, S, d_model = x.shape
    d_head = d_model // num_heads
    x = x.reshape(B, S, num_heads, d_head)
    return x.transpose(1, 2)
    pass

# Step 14 - merge_heads
import torch

def merge_heads(x):
    """Merge (B, num_heads, S, d_head) back to (B, S, num_heads*d_head)."""
    # TODO: merge the multi-head dimension back into the model dimension
    B, num_heads, S, d_head = x.shape
    x = x.transpose(1, 2)
    return x.reshape(B, S, num_heads * d_head)
    pass

# Step 15 - project_qkv
def project_qkv(x, wq, bq, wk, bk, wv, bv):
    # TODO: project x into separate query, key, and value tensors using three linear layers.
    q = linear_projection(x, wq, bq)
    k = linear_projection(x, wk, bk)
    v = linear_projection(x, wv, bv)
    return q, k, v
    pass

# Step 16 - split_qkv_into_heads
import torch

def split_qkv_into_heads(q, k, v, num_heads):
    # TODO: reshape q, k, v from (B, S, d_model) into (B, num_heads, S, d_head) each
    q = split_into_heads(q, num_heads)
    k = split_into_heads(k, num_heads)
    v = split_into_heads(v, num_heads)
    return q, k, v
    pass

# Step 17 - multi_head_attention_scores
import torch

def multi_head_attention_scores(q_h, k_h, v_h, mask=None):
    """Run scaled dot-product attention in parallel across all heads.

    q_h, k_h, v_h: (B, num_heads, S, d_head)
    mask: broadcastable to (B, num_heads, S, S) or None
    returns: (B, num_heads, S, d_head)
    """
    # TODO: run scaled dot-product attention across the head axis
    values = scaled_dot_product_attention(q_h, k_h, v_h, mask)
    return values
    pass

# Step 18 - merge_and_output_project
import torch

def merge_and_output_project(context_heads, wo, bo):
    """Merge heads back to d_model and apply the output projection."""
    # TODO: merge multi-head context to (B, S, d_model) then apply linear projection with wo, bo
    x = merge_heads(context_heads)
    return linear_projection(x, wo, bo)
    pass

# Step 19 - multi_head_self_attention
import torch

def multi_head_self_attention(x, params, num_heads, mask=None):
    """Run full multi-head self-attention: QKV proj, head split, attention, merge, output proj."""
    # TODO: compose project_qkv, split_qkv_into_heads, multi_head_attention_scores, merge_and_output_project.
    q, k, v = project_qkv(x, params['wq'], params['bq'], params['wk'], params['bk'], params['wv'], params['bv'])
    q_h, k_h, v_h = split_qkv_into_heads(q, k, v, num_heads)
    context_heads = multi_head_attention_scores(q_h, k_h, v_h, mask)
    x = merge_and_output_project(context_heads, params['wo'], params['bo'])
    return x
    pass

# Step 20 - gelu_activation
import torch

def gelu_activation(x):
    """Apply the exact (erf-based) GELU activation elementwise to x."""
    # TODO: implement GELU(x) = x * 0.5 * (1 + erf(x / sqrt(2)))
    gelu = x * 0.5 * (1 + torch.erf(x / math.sqrt(2)))
    return gelu
    pass

# Step 21 - mlp_first_layer
import torch

def mlp_first_layer(x, w1, b1):
    """Apply the first linear layer of the MLP block followed by GELU."""
    # TODO: project x to the feed-forward dimension and apply GELU
    linear_x = linear_projection(x, w1, b1)
    gelu_x = gelu_activation(linear_x)
    return gelu_x
    pass

# Step 22 - mlp_second_layer
import torch

def mlp_second_layer(h, w2, b2):
    # TODO: project the MLP hidden activations back down to d_model using w2 and b2
    return linear_projection(h, w2, b2)
    pass

# Step 23 - mlp_block
import torch

def mlp_block(x, params):
    """Two-layer position-wise MLP with GELU between the layers."""
    # TODO: Assemble the position-wise two-layer MLP block with GELU between layers.
    first_x = mlp_first_layer(x, params['w1'], params['b1'])
    second_x = mlp_second_layer(first_x, params['w2'], params['b2'])
    return second_x
    pass

# Step 24 - compute_layernorm_stats
import torch

def compute_layernorm_stats(x, eps=1e-5):
    # TODO: return (mean, var) along the last dim, each with shape (..., 1).
    mean = torch.mean(x, -1, keepdim=True)
    var = torch.var(x, -1, keepdim=True, correction=0)
    return mean, var
    pass

# Step 25 - layer_norm
import torch

def layer_norm(x, gamma, beta, eps=1e-5):
    # TODO: normalize the last dim of x and apply learnable scale gamma and shift beta
    mean, var = compute_layernorm_stats(x, eps)
    x_hat = (x - mean) / torch.sqrt(eps + var)
    y = x_hat * gamma + beta
    return y

    pass

# Step 26 - residual_add
import torch

def residual_add(residual, sublayer_output):
    """Add residual skip connection to a sublayer's output."""
    # TODO: return the element-wise sum of residual and sublayer_output
    return sublayer_output + residual
    pass

# Step 27 - pre_norm_sublayer
import torch

def pre_norm_sublayer(x, gamma, beta, sublayer_fn):
    """Apply pre-norm: LN(x) -> sublayer -> add residual x."""
    # TODO: layer-normalize x, run sublayer_fn on it, then add the residual
    ln_x = layer_norm(x, gamma, beta, eps=1e-5)
    sublayer_x = sublayer_fn(ln_x)
    y = residual_add(x, sublayer_x)
    return y
    pass

# Step 28 - vision_encoder_block
import torch

def vision_encoder_block(x, block_params, num_heads):
    # TODO: pre-norm MHSA sublayer, then pre-norm MLP sublayer, both with residuals.
    # the pre-norm MHSA sublayer: y = x + Attn(LN(x))
    attn_params = block_params['attn']
    def attn_layer(ln_x):
        return multi_head_self_attention(ln_x, attn_params, num_heads, mask=None)
    y = pre_norm_sublayer(x, block_params['ln1_gamma'], block_params['ln1_beta'], attn_layer)

    # the pre-norm MLP sublayer
    mlp_params = block_params['mlp']
    def mlp_layer(x):
        return mlp_block(x, mlp_params)
    z = pre_norm_sublayer(y, block_params['ln2_gamma'], block_params['ln2_beta'], mlp_layer)
    return z
    pass

# Step 29 - vision_encoder
import torch

def vision_encoder(patch_sequence, encoder_params, num_heads):
    """Stack ViT encoder blocks then apply a final layer norm to the patch sequence."""
    # TODO: run patch_sequence through every block in encoder_params['blocks'], then final layer norm.
    # run the block loop
    for block in encoder_params['blocks']:
        patch_sequence = vision_encoder_block(patch_sequence, block, num_heads)

    ln_z = layer_norm(patch_sequence, encoder_params['final_ln_gamma'], encoder_params['final_ln_beta'], eps=1e-5)
    return ln_z
    pass

# Step 30 - extract_patch_features
import torch

def extract_patch_features(encoder_output):
    """Drop the [CLS] token from a ViT encoder output of shape (B, num_patches+1, d_model)."""
    # TODO: drop the class token and return only patch feature tokens
    B, S, D = encoder_output.shape
    return encoder_output[0:B, 1:S, 0:D]
    pass

# Step 31 - projector_first_layer
import torch

def projector_first_layer(patch_features, w1, b1):
    # TODO: apply the first projector linear layer followed by GELU
    y = patch_features @ w1 + b1
    gelu_y = gelu_activation(y)
    return gelu_y
    pass

# Step 32 - projector_second_layer
import torch

def projector_second_layer(hidden, w2, b2):
    """Map hidden activations (N, D_hidden) into the language space (N, D_lang)."""
    # TODO: apply the second linear layer of the projector (no activation).
    return hidden @ w2 + b2
    pass

# Step 33 - vision_language_projector
import torch

def vision_language_projector(patch_features, params):
    """Map (N, D_vision) patch features to (N, D_lang) image tokens."""
    # TODO: chain the two projector layers using params 'w1','b1','w2','b2'.
    first_result = projector_first_layer(patch_features, params['w1'], params['b1'])
    second_result = projector_second_layer(first_result, params['w2'], params['b2'])
    return second_result
    pass

# Step 34 - build_token_vocabulary
def build_token_vocabulary(texts, image_token='<image>', pad_token='<pad>'):
    # TODO: Build a whitespace token-to-id vocabulary with pad at 0 and image token at 1.
    token_ids = {pad_token: 0, image_token: 1}

    # no duplicate words
    words = set()
    for text in texts:
        # split the text and update
        words.update(text.split())

    for word in sorted(words):
        if word not in token_ids:
            token_ids[word] = len(token_ids)

    return token_ids
    pass

# Step 35 - encode_text_to_ids
def encode_text_to_ids(text, vocab):
    # TODO: split text on whitespace and map each token to its vocab id
    vocab_ids = []
    for word in text.split():
        vocab_ids.append(vocab[word])

    return vocab_ids
    pass

# Step 36 - embed_token_ids
import torch

def embed_token_ids(token_ids, embedding_matrix):
    """Look up embedding vectors for each token id.

    Args:
        token_ids: Long tensor of shape (T,) with values in [0, V).
        embedding_matrix: Tensor of shape (V, D_lang).

    Returns:
        Tensor of shape (T, D_lang).
    """
    # TODO: select the row of embedding_matrix for each token id
    '''
    V, D_lang = emb.shape
    T = len(token_ids)
    embed_tok_ids = torch.zeros(T, D_lang)
    t = 0
    
    for idx in token_ids:
        embed_tok_ids[t, :] = embedding_matrix[idx, :]
        t += 1
    
    return embed_tok_ids
    '''
    return embedding_matrix[token_ids] 
    pass

# Step 37 - add_text_position_embeddings
import torch

def add_text_position_embeddings(text_embeddings, position_embeddings):
    """Add learnable position embeddings to text token embeddings.

    text_embeddings: (..., T, D_lang)
    position_embeddings: (T_max, D_lang) with T_max >= T
    returns: (..., T, D_lang)
    """
    # TODO: add the first T rows of position_embeddings to text_embeddings
    T, D_lang = text_embeddings.shape[-2:]
    if T > position_embeddings.size(0):
        raise ValueError("Text sequence exceeds the available position embeddings")
    pos_emb = position_embeddings[0:T, 0:D_lang]
    return text_embeddings + pos_emb
    
    pass

# Step 38 - find_image_placeholder_positions
import torch

def find_image_placeholder_positions(token_ids, image_token_id):
    """Return a list of indices where token_ids == image_token_id."""
    # TODO: scan token_ids and return every position whose value equals image_token_id
    image_id = []
    
    for idx in range(len(token_ids)):
        if token_ids[idx] == image_token_id:
            image_id.append(idx)
    
    return image_id
    pass

# Step 39 - insert_image_tokens
import torch

def insert_image_tokens(text_embeddings, image_tokens, placeholder_position):
    """Splice image tokens into the text embedding sequence at the placeholder slot."""
    # TODO: replace text_embeddings[placeholder_position] with the N image_tokens rows
    # difficult approach
    '''
    T, D = text_embeddings.shape
    N, _ = image_tokens.shape
    splice_embed = torch.zeros(T-1+N, D)
    splice_embed[0:placeholder_position, :] = text_embeddings[0:placeholder_position, :]
    splice_embed[placeholder_position+N:T-1+N, :] = text_embeddings[placeholder_position+1:T, :]
    splice_embed[placeholder_position:placeholder_position+N] = image_tokens
    return splice_embed
    '''

    # easy approach
    return torch.cat((text_embeddings[0:placeholder_position, :], 
    image_tokens, text_embeddings[placeholder_position+1:, :]), 0)
    pass

# Step 40 - build_multimodal_embeddings
import torch

def build_multimodal_embeddings(token_ids, image_tokens, embedding_matrix, position_embeddings, image_token_id):
    # TODO: build fused multimodal embeddings by embedding text, adding positions, and splicing image tokens.
    embed_tok_ids = embed_token_ids(token_ids, embedding_matrix)
    text_emb = add_text_position_embeddings(embed_tok_ids, position_embeddings)
    image_place = find_image_placeholder_positions(token_ids, image_token_id)
    
    multi_embed = text_emb
    for pos in reversed(image_place):
        multi_embed = insert_image_tokens(multi_embed, image_tokens, pos)

    return multi_embed
    pass

# Step 41 - build_label_tensor
import torch

def build_label_tensor(token_ids, image_token_id, pad_token_id, num_image_tokens, ignore_index=-100):
    """Build the label tensor aligned to the fused multimodal sequence."""
    # TODO: expand image placeholders, mask image and pad positions with ignore_index
    image_ids = find_image_placeholder_positions(token_ids, image_token_id)
    labels = token_ids.masked_fill(token_ids == pad_token_id, ignore_index)
    image_label = token_ids.new_full((num_image_tokens,), ignore_index)

    for p in reversed(image_ids):
        labels = torch.cat((labels[:p], image_label, labels[p+1:]), 0)
    return labels
    pass

# Step 42 - build_causal_mask
import torch

def build_causal_mask(seq_len, *, device=None, dtype=None):
    """Return a (seq_len, seq_len) additive causal mask: 0 on/under diag, -inf above."""
    # TODO: build a lower-triangular additive mask with 0 allowed and -inf blocked
    mask = torch.full((seq_len, seq_len), float('-inf'), device=device, dtype=dtype)
    return torch.triu(mask, diagonal=1)
    pass

# Step 43 - decoder_block
def decoder_block(x, params, causal_mask):
    # TODO: run a pre-norm masked self-attention sublayer then a pre-norm MLP sublayer over x.
    # self-attention sublayer
    attn_params = params['attn']
    def attn_layer(x):
        single = x.ndim == 2
        if single:
            x = x.unsqueeze(0)
        y = multi_head_self_attention(x, attn_params, params['num_heads'], causal_mask)
        return y.squeeze(0) if single else y
    
    attn_y = pre_norm_sublayer(x, params['ln1']['gamma'], params['ln1']['beta'], attn_layer)
    
    # mlp sublayer
    mlp_params = params['mlp']
    def mlp_layer(x):
        return mlp_block(x, mlp_params)
    
    mlp_y = pre_norm_sublayer(attn_y, params['ln2']['gamma'], params['ln2']['beta'], mlp_layer)
    
    return mlp_y
    pass

# Step 44 - language_model_decoder
import torch

def language_model_decoder(x, blocks_params, causal_mask):
    # TODO: apply every decoder block in blocks_params sequentially to x and return the result
    for block in blocks_params:
        x = decoder_block(x, block, causal_mask) 

    return x
    pass

# Step 45 - final_layer_norm
import torch

def final_layer_norm(x, gamma, beta):
    # TODO: apply the existing layer_norm primitive to x using gamma and beta.
    return layer_norm(x, gamma, beta, eps=1e-5)
    pass

# Step 46 - language_model_head
def language_model_head(x, w_out, b_out):
    # TODO: project hidden states (L, D) to vocabulary logits (L, V) using w_out and b_out
    return x @ w_out + b_out
    pass

# Step 47 - encode_image_to_tokens
def encode_image_to_tokens(image, vision_params, projector_params):
    """Encode a single image and return (N, D_text) projected patch embeddings."""
    if image.ndim == 3:
        image = image.unsqueeze(0)
    return encode_image_batch(image, vision_params, projector_params).squeeze(0)


def encode_image_batch(images, vision_params, projector_params):
    """Encode (B, C, H, W) images to (B, N, D_text), preserving a singleton batch."""
    image_patch = split_image_into_patches(images, vision_params['patch_size'])
    flat_patch = flatten_patches(image_patch)
    patch_embeddings = project_patches_to_embeddings(
        flat_patch, vision_params['patch_proj_weight'], vision_params['patch_proj_bias']
    )
    tokens_with_cls = prepend_class_token(patch_embeddings, vision_params['class_token'])
    patch_sequence = add_position_embeddings(tokens_with_cls, vision_params['position_embeddings'])
    encoded_tokens = vision_encoder(patch_sequence, vision_params, vision_params['num_heads'])
    patch_features = extract_patch_features(encoded_tokens)
    return vision_language_projector(patch_features, projector_params)

# Step 48 - vision_language_forward
def vision_language_forward(image, token_ids, params):
    # TODO: route image + token_ids through the full vision-language model and return (L, V) logits.
    if image is None and "emb" in params and "w_out" in params:
        return params["emb"][token_ids] @ params["w_out"]
    
    image_tokens = encode_image_to_tokens(image, params['vision'], params['projector'])
    multi_embeddings = build_multimodal_embeddings(
        token_ids, image_tokens, params['embedding'], params['pos_embedding'], params['image_token_id']
    )
    return _decode_logits(multi_embeddings, params)


def decode_caption_batch(image_tokens, text_ids, params):
    """Return (B, T, V) next-token logits for right-padded (B, T) caption inputs.

    Each row starts with <bos>. The leading <image> is implicit, so the first
    text token uses position 1, just as in the single-example forward pass.
    """
    text = embed_token_ids(text_ids, params['embedding'])
    text = add_text_position_embeddings(text, params['pos_embedding'][1:])
    fused = torch.cat((image_tokens, text), dim=1)
    return _decode_logits(fused, params, start=image_tokens.size(1))


def _decode_logits(fused, params, start=0):
    """Decode the full context, then project only the requested positions."""
    mask = build_causal_mask(fused.size(-2), device=fused.device, dtype=fused.dtype)
    hidden = language_model_decoder(fused, params['decoder_blocks'], mask)
    norm = params['final_ln']
    hidden = final_layer_norm(hidden[..., start:, :], norm['gamma'], norm['beta'])
    return language_model_head(hidden, params['lm_head']['w_out'], params['lm_head']['b_out'])

# Step 49 - shift_logits_and_labels
import torch

def shift_logits_and_labels(logits, labels):
    # TODO: align each logit with the next-position label and return (shifted_logits, shifted_labels).
    return logits[:-1], labels[1:]
    pass

# Step 50 - per_position_cross_entropy
import torch

def per_position_cross_entropy(shifted_logits, shifted_labels, ignore_index=-100):
    """Per-position next-token cross-entropy with 0 at ignored positions."""
    # TODO: log-softmax over vocab, gather target log-probs, zero out ignored positions
    log_softmax = torch.log_softmax(shifted_logits, dim=1)
    ignored = shifted_labels == ignore_index
    safe_labels = shifted_labels.masked_fill(ignored, 0)
    target_log = torch.gather(log_softmax, 1, safe_labels.unsqueeze(1)).squeeze(1)
    return (-target_log).masked_fill(ignored, 0.0)
    pass

# Step 51 - masked_mean_loss
import torch

def masked_mean_loss(per_position_losses, shifted_labels, ignore_index=-100):
    """Average per-position losses over positions whose label != ignore_index."""
    # TODO: average per_position_losses over positions where shifted_labels != ignore_index
    keep_labels = shifted_labels != ignore_index
    target_loss = per_position_losses[keep_labels]
    
    if target_loss.numel() == 0:
        return target_loss.sum()

    masked_mean = torch.mean(target_loss)
    return masked_mean
    pass

# Step 52 - greedy_next_token
def greedy_next_token(logits):
    # TODO: return the int token id with the highest logit at the final position
    max_idx = torch.argmax(logits, dim=-1)
    max_idx = max_idx[-1]
    return max_idx.item()
    pass

# Step 53 - apply_temperature
import torch

def apply_temperature(logits, temperature):
    """Scale logits by dividing by temperature."""
    # TODO: return a tensor of logits rescaled by the temperature value
    return logits / temperature
    pass

# Step 54 - top_k_filter
import torch

def top_k_filter(logits, k):
    """Keep only the top-k logits; set all others to -inf."""
    # TODO: keep top-k logits, replace the rest with -inf
    if k > len(logits) or k == 0:
        return logits
    
    top_k, top_idx = torch.topk(logits, k, -1)
    filtered = torch.full_like(logits, float('-inf'))
    filtered[top_idx] = logits[top_idx]
    # filtered = filtered.scatter(dim=-1, index=top_idx, src=top_k)
    return filtered
    pass

# Step 55 - sample_from_logits
import torch

def sample_from_logits(logits):
    """Sample a token id from softmax(logits).

    Args:
        logits: 1D tensor of shape (V,)
    Returns:
        int token id
    """
    # TODO: turn logits into a categorical distribution and draw one token id
    softmax_logits = torch.softmax(logits, dim=0)
    token_id = torch.multinomial(softmax_logits, 1)
    return token_id.item()
    pass

# Step 56 - generate_caption
def generate_caption(image, prompt_ids, params, max_new_tokens, temperature=1.0, top_k=0, do_sample=False):
    # TODO: autoregressively generate token ids by repeatedly calling vision_language_forward.
    token_ids = prompt_ids

    # repeat 'max_new_tokens' steps
    for step in range(max_new_tokens):
        logits = vision_language_forward(image, token_ids, params)
        new_logits = logits[-1]

        if do_sample is False:
            token_idx = greedy_next_token(logits)
        else:
            scaled_logits = apply_temperature(new_logits, temperature)
            filtered_logits = top_k_filter(scaled_logits, top_k)
            token_idx = sample_from_logits(filtered_logits)
        
        token_ids = torch.cat((token_ids, token_ids.new_tensor([token_idx])), 0)

    return token_ids.tolist()
    pass

# Step 57 - initialize_vlm_parameters
def initialize_vlm_parameters(config, seed=0):
    # TODO: build the full params dict with leaf tensors requiring grad for every component.
    generator = torch.manual_seed(seed)
    params_dict = {'vision': None, 'projector': None, 'embedding': None, 
    'pos_embedding': None, 'decoder_blocks': None, 'final_ln': None, 
    'lm_head': None, 'image_token_id': None, 'num_image_tokens': None}

    # parameters from config
    d_vision = config['d_vision']
    d_text = config.get('d_text', config.get('d_lang'))
    vocab_size = config['vocab_size']
    patch_dim = 3 * config['patch_size']**2
    num_patches = (config['image_size'] // config['patch_size'])**2

    num_vision_layers = config.get('num_vision_layers', config.get('n_layers_vision'))

    num_decoder_layers = config.get('num_decoder_layers', config.get('n_layers_decoder'))

    max_text_len = config.get('max_text_len', config.get('max_seq_len'))

    num_vision_heads = config.get('num_vision_heads', 1)
    num_decoder_heads = config.get('num_decoder_heads', 1)

    mlp_hidden_vision = config.get('mlp_hidden_vision', 4 * d_vision)

    mlp_hidden_text = config.get('mlp_hidden_text', 4 * d_text)

    # weight tensor
    def weight_initialize(*shape):
        return (
            torch.empty(*shape)
            .normal_(mean=0, std=0.02, generator=generator)
            .requires_grad_(True)
        )
    
    # layernorm
    def layernorm_layer(d_model):
        return {
            'gamma': torch.ones(d_model, requires_grad=True),
            'beta': torch.zeros(d_model, requires_grad=True)
        }
    
    # Attn layer
    def attn_layer(d_model):
        return {
            'wq': weight_initialize(d_model, d_model),
            'bq': torch.zeros(d_model, requires_grad=True),

            'wk': weight_initialize(d_model, d_model),
            'bk': torch.zeros(d_model, requires_grad=True),

            'wv': weight_initialize(d_model, d_model),
            'bv': torch.zeros(d_model, requires_grad=True),

            'wo': weight_initialize(d_model, d_model),
            'bo': torch.zeros(d_model, requires_grad=True)
        }
    
    # mlp layer
    def mlp_layer(d_model, d_hidden):
        return {
            'w1': weight_initialize(d_hidden, d_model),
            'b1': torch.zeros(d_hidden, requires_grad=True),

            'w2': weight_initialize(d_model, d_hidden),
            'b2': torch.zeros(d_model, requires_grad=True),
        }

    # vision encoder: Attn, MLP, LayerNorms
    params_dict['vision'] = {
        'num_heads': num_vision_heads,
        'patch_size': config['patch_size'],
        'patch_proj_weight': weight_initialize(d_vision, patch_dim),
        'patch_proj_bias': torch.zeros(d_vision, requires_grad=True),
        'class_token': weight_initialize(1, 1, d_vision),
        'position_embeddings': weight_initialize(
            1, num_patches + 1, d_vision
        ),
        'blocks': [],
        'final_ln_gamma': torch.ones(d_vision, requires_grad=True),
        'final_ln_beta': torch.zeros(d_vision, requires_grad=True)
    }

    # vision encoder blocks
    for _ in range(num_vision_layers):
        params_dict['vision']['blocks'].append({
            'num_heads': num_vision_heads,
            'ln1_gamma': torch.ones(d_vision, requires_grad=True),
            'ln1_beta': torch.zeros(d_vision, requires_grad=True),
            'attn': attn_layer(d_vision),
            'ln2_gamma': torch.ones(d_vision, requires_grad=True),
            'ln2_beta': torch.zeros(d_vision, requires_grad=True),
            'mlp': mlp_layer(d_vision, mlp_hidden_vision)
        })
    
    # vision-language projector
    params_dict['projector'] = {
        'w1': weight_initialize(d_vision, d_text),
        'b1': torch.zeros(d_text, requires_grad=True),

        'w2': weight_initialize(d_text, d_text),
        'b2': torch.zeros(d_text, requires_grad=True)
    }

    # token embedding
    params_dict['embedding'] = weight_initialize(vocab_size, d_text)

    # positional embedding
    params_dict['pos_embedding'] = weight_initialize(max_text_len, d_text)

    # decoder block
    params_dict['decoder_blocks'] = []
    for _ in range(num_decoder_layers):
        params_dict['decoder_blocks'].append({
            'num_heads': num_decoder_heads,
            'ln1': layernorm_layer(d_text),
            'attn': attn_layer(d_text),
            'ln2': layernorm_layer(d_text),
            'mlp': mlp_layer(d_text, mlp_hidden_text)
        })
    
    # final layernorm
    params_dict['final_ln'] = layernorm_layer(d_text)

    # lm head
    params_dict['lm_head'] = {
        'w_out': weight_initialize(d_text, vocab_size),
        'b_out': torch.zeros(vocab_size, requires_grad=True)
    }

    # image token id
    params_dict['image_token_id'] = config.get('image_token_id', 1)

    # num image tokens
    params_dict['num_image_tokens'] = config['num_image_tokens']

    return params_dict
    pass

# Step 58 - collect_parameters
def collect_parameters(params):
    # TODO: recursively collect every leaf torch.Tensor with requires_grad=True into a flat list
    result = []

    # recursively collect every leaf
    if isinstance(params, dict):
        for param in params.values():
            result.extend(collect_parameters(param))
    
    elif isinstance(params, (list, tuple)):
        for param in params:
            result.extend(collect_parameters(param))
    
    elif isinstance(params, torch.Tensor):
        if params.requires_grad is True and params.is_leaf:
            result.append(params)

    return result
    pass

# Step 59 - zero_gradients
def zero_gradients(parameter_list):
    # TODO: reset the .grad attribute of every parameter tensor to zero in place
    for param in parameter_list:
        if param.grad is not None:
            param.grad.zero_()
    pass

# Step 60 - training_step
def training_step(image, token_ids, labels, params, parameter_list, learning_rate):
    """Run one optimization step: zero grads, forward, loss, backward, SGD update. Return the scalar loss."""
    # TODO: zero grads, compute loss via the upstream helpers, backprop, then update each parameter in place
    zero_gradients(parameter_list)
    logits = vision_language_forward(image, token_ids, params)
    shifted_logits, shifted_labels = shift_logits_and_labels(logits, labels)
    per_position_losses = per_position_cross_entropy(shifted_logits, shifted_labels, ignore_index=-100)
    loss = masked_mean_loss(per_position_losses, shifted_labels, ignore_index=-100)
    loss.backward()

    with torch.no_grad():
        for param in parameter_list:
            if param.grad is not None:
                param -= learning_rate * param.grad
        
    return loss
    pass

# Step 61 - apply_gradient_update
def apply_gradient_update(parameters, learning_rate):
    # TODO: apply p.data -= learning_rate * p.grad in-place for each parameter with a populated grad.
    with torch.no_grad():
        for param in parameters:
            if param.grad is not None:
                param -= learning_rate * param.grad
    
    return parameters
    pass

# Step 62 - run_training_loop
def run_training_loop(params, batch, num_steps, learning_rate):
    # TODO: run num_steps of training_step over the batch and return a list of losses
    losses = []
    parameter_list = collect_parameters(params)

    for _ in range(num_steps):
        loss = training_step(batch['image'], batch['token_ids']
        , batch['labels'], params, parameter_list, learning_rate)

        losses.append(float(loss.detach()) if torch.is_tensor(loss) else loss)
    
    return losses
    pass

