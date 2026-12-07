---
layout: page
permalink: /repositories/
title: Repositories
description: my public code on GitHub, with a one-line summary of each.
nav: true
nav_order: 4
---

{% if site.data.repositories.github_users %}

## GitHub users

<div class="repositories d-flex flex-wrap flex-md-row flex-column justify-content-between align-items-center">
  {% for user in site.data.repositories.github_users %}
    {% include repository/repo_user.liquid username=user %}
  {% endfor %}
</div>

---

{% if site.repo_trophies.enabled %}
{% for user in site.data.repositories.github_users %}
{% if site.data.repositories.github_users.size > 1 %}

  <h4>{{ user }}</h4>
  {% endif %}
  <div class="repositories d-flex flex-wrap flex-md-row flex-column justify-content-between align-items-center">
  {% include repository/repo_trophies.liquid username=user %}
  </div>

---

{% endfor %}
{% endif %}
{% endif %}

{% if site.data.repositories.repo_groups %}
{% assign owner = site.data.repositories.github_users | first %}

<style>
  .repo-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
    gap: 1rem;
    margin-bottom: 2rem;
  }
  .repo-card {
    display: flex;
    flex-direction: column;
    border: 1px solid var(--global-divider-color);
    border-radius: 6px;
    padding: 0.9rem 1rem;
    background-color: var(--global-card-bg-color, transparent);
    transition: border-color 0.15s ease, box-shadow 0.15s ease;
  }
  .repo-card:hover {
    border-color: var(--global-theme-color);
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.08);
  }
  .repo-card-title {
    font-weight: 600;
    font-size: 1rem;
    margin-bottom: 0.35rem;
  }
  .repo-card-desc {
    font-size: 0.875rem;
    color: var(--global-text-color-light);
    flex-grow: 1;
    margin-bottom: 0.5rem;
  }
  .repo-card-name {
    font-family: monospace;
    font-size: 0.75rem;
    color: var(--global-text-color-light);
    word-break: break-all;
  }
</style>

<div class="repo-groups">
{% for group in site.data.repositories.repo_groups %}
  <h2>{{ group.title }} <small class="text-muted">({{ group.repos.size }})</small></h2>
  <div class="repo-grid">
    {% for repo in group.repos %}
      <div class="repo-card">
        <a class="repo-card-title" href="https://github.com/{{ owner }}/{{ repo.name }}" target="_blank" rel="noopener noreferrer">{{ repo.title }}</a>
        <div class="repo-card-desc">{{ repo.description }}</div>
        <div class="repo-card-name"><i class="fa-brands fa-github"></i> {{ repo.name }}</div>
      </div>
    {% endfor %}
  </div>
{% endfor %}
</div>
{% endif %}
